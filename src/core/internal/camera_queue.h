// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <memory>
#include <mutex>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace visiong::camera {

inline int retry_ioctl(int fd, unsigned long request, void* arg) {
    int result;
    do { result = ::ioctl(fd, request, arg); } while (result < 0 && errno == EINTR);
    return result;
}

struct QueueBuffer {
    v4l2_buffer value{};
    v4l2_plane plane{};

    explicit QueueBuffer(v4l2_buf_type type, unsigned index = 0, v4l2_memory memory = V4L2_MEMORY_MMAP) {
        value.index = index;
        value.type = type;
        value.memory = memory;
        if (type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
            value.m.planes = &plane;
            value.length = 1;  // Both NV12 (not NV12M) and GREY use one allocation.
        }
    }
    QueueBuffer(const QueueBuffer&) = delete;
    QueueBuffer& operator=(const QueueBuffer&) = delete;
};

// One queue per open. A late MB callback can never submit to a recycled
// numeric fd, even when another camera opens during the callback.
struct QueueState {
    std::mutex mutex;
    int fd;
    const v4l2_buf_type type;
    const v4l2_memory memory;
    std::atomic<uint64_t> requeue_errors{0};

    QueueState(int fd, v4l2_buf_type type, v4l2_memory memory) : fd(fd), type(type), memory(memory) {}

    bool enqueue(unsigned index, int dma_fd, unsigned length) {
        QueueBuffer buf(type, index, memory);
        if (memory == V4L2_MEMORY_DMABUF) {
            if (type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
                buf.plane.m.fd = dma_fd;
                buf.plane.length = length;
            } else {
                buf.value.m.fd = dma_fd;
                buf.value.length = length;
            }
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (fd < 0 || !retry_ioctl(fd, VIDIOC_QBUF, &buf.value)) return true;
        ++requeue_errors;
        return false;
    }

    void detach() {
        std::lock_guard<std::mutex> lock(mutex);
        fd = -1;
    }
};

// Export once per slot. Prefer mapping the DMA-BUF rather than the V4L2
// device: holding an ImageBuffer after close must not hold the video node open.
struct CaptureSlot {
    std::shared_ptr<QueueState> queue;
    const unsigned index;
    void* data = MAP_FAILED;
    size_t length = 0;
    int dma_fd = -1;
    std::shared_ptr<void> imported;  // Owns both mapping and fd for MMZ allocations.

    CaptureSlot(std::shared_ptr<QueueState> state, unsigned index) : queue(std::move(state)), index(index) {}
    CaptureSlot(const CaptureSlot&) = delete;
    CaptureSlot& operator=(const CaptureSlot&) = delete;
    bool enqueue() const { return queue->enqueue(index, dma_fd, static_cast<unsigned>(length)); }
    ~CaptureSlot() {
        if (imported) return;
        if (data != MAP_FAILED) ::munmap(data, length);
        if (dma_fd >= 0) ::close(dma_fd);
    }

    bool map(int fd, size_t min_bytes, bool allow_dma) {
        QueueBuffer buf(queue->type, index);
        if (retry_ioctl(fd, VIDIOC_QUERYBUF, &buf.value)) return false;
        const bool multi = queue->type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        length = multi ? buf.plane.length : buf.value.length;
        if (!length || length < min_bytes) return false;
        if (allow_dma) {
            v4l2_exportbuffer exp{};
            exp.type = queue->type;
            exp.index = index;
            exp.flags = O_CLOEXEC | O_RDWR;
            exp.fd = -1;
            if (!retry_ioctl(fd, VIDIOC_EXPBUF, &exp) && exp.fd >= 0) {
                dma_fd = exp.fd;
                data = ::mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, dma_fd, 0);
                if (data != MAP_FAILED) return true;
                ::close(dma_fd);
                dma_fd = -1;
            }
        }
        const off_t offset = multi ? buf.plane.m.mem_offset : buf.value.m.offset;
        data = ::mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset);
        return data != MAP_FAILED;
    }
};

// Exactly one return per DQBUF. The owner is either the capture stack or
// the final Rockchip MB reference, including asynchronous device users.
struct FrameLease {
    std::shared_ptr<CaptureSlot> slot;
    FrameLease() = default;
    FrameLease(const FrameLease&) = delete;
    FrameLease& operator=(const FrameLease&) = delete;
    FrameLease(FrameLease&& other) noexcept : slot(std::move(other.slot)) {}
    ~FrameLease() { if (slot) slot->enqueue(); }
};

// Wait only for the first frame. A nonblocking drain must not restart the
// timeout or wait for a future frame when the consumer is already caught up.
inline int dequeue(int fd, QueueBuffer& buf, bool wait) {
    using namespace std::chrono;
    const auto deadline = wait ? steady_clock::now() + seconds(2) : steady_clock::time_point{};
    for (;;) {
        if (!retry_ioctl(fd, VIDIOC_DQBUF, &buf.value)) return 0;
        if (errno != EAGAIN) return -1;
        if (!wait) return 1;
        pollfd event{fd, POLLIN, 0};
        int result;
        do {
            const auto ms = duration_cast<milliseconds>(deadline - steady_clock::now()).count();
            if (ms < 0) { errno = ETIMEDOUT; return -1; }
            result = ::poll(&event, 1, static_cast<int>(ms) + 1);
        } while (result < 0 && errno == EINTR);
        if (result < 0) return -1;
        if (result == 0) { errno = ETIMEDOUT; return -1; }
        if (!(event.revents & POLLIN)) { errno = EIO; return -1; }
    }
}

}  // namespace visiong::camera
