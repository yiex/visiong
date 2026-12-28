// SPDX-License-Identifier: LGPL-3.0-or-later
#include "visiong/modules/DisplayUSB.h"

#include "visiong/core/ImageBuffer.h"
#include "visiong/modules/MppEncoderManager.h"
#include "core/internal/runtime_init.h"
#include "modules/internal/mpp_utils.h"
#include "modules/internal/usb_jpeg.h"

#include "core/internal/queued_frame.h"
#include <atomic>
#include <condition_variable>
#include <exception>
#include <optional>
#include <thread>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <fcntl.h>
#include <mutex>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

namespace {
int service_fd() {
    const char* text = std::getenv("VGP_FD");
    if (!text || !*text) return -1;
    char* end = nullptr;
    errno = 0;
    const long fd = std::strtol(text, &end, 10);
    return errno || *end || fd < 3 || fd > INT_MAX ? -1 : static_cast<int>(fd);
}

int connected_stream() noexcept {
    const int fd = service_fd();
    sockaddr_storage peer{};
    socklen_t addr_size = sizeof(peer);
    int type = 0;
    socklen_t type_size = sizeof(type);
    if (fd < 0 || getpeername(fd, reinterpret_cast<sockaddr*>(&peer), &addr_size) ||
        peer.ss_family != AF_UNIX ||
        getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &type_size) || type != SOCK_STREAM) {
        return -1;
    }
    return fd;
}

int open_stream() {
    const int fd = connected_stream();
    if (fd < 0)
        throw std::runtime_error("DisplayUSB needs VGP_FD. Run this script from VigIDE USB.");
    const int owned = fcntl(fd, F_DUPFD_CLOEXEC, 3);
    if (owned < 0) throw std::runtime_error("Cannot duplicate the VisionG USB socket.");
    return owned;
}

}  // namespace

bool DisplayUSB::available() noexcept { return connected_stream() >= 0; }

struct DisplayUSB::Impl {
    // Producers are serialized, but a blocked encoder/sender never holds
    // either lock. The worker touches only state, never the producer lock.
    std::mutex producer;
    std::mutex state;
    std::condition_variable changed;
    int quality;
    int preferred;
    std::atomic<int> channel{-1};
    int fd;
    DisplayUSBStats counters;
    struct Job {
        ImageBuffer image;
        int quality;
    };
    std::optional<Job> next;
    std::thread worker;
    std::exception_ptr error;
    bool stopping = false;

    Impl(int q, int requested)
        : quality(visiong::mpp::clamp_quality(q)), preferred(requested), fd(open_stream()) {}

    bool transfer(const void* a, size_t n, const void* b, size_t m, uint32_t width, uint32_t height) {
        if (!visiong::usb::write_frame(fd, a, n, b, m, width, height)) return false;
        std::lock_guard<std::mutex> guard(state);
        ++counters.sent;
        counters.bytes += n + m;
        return true;
    }

    // Called by the worker, or synchronously after drain() with producers excluded.
    bool encode(const ImageBuffer& image, int q) {
        if (channel < 0) {
            if (!visiong_init_sys_if_needed()) return false;
            channel = MppEncoderManager::getInstance().acquireDedicatedChannel(preferred);
            if (channel < 0) return false;
        }
        const auto send = [&](const MppJpegView& packet) {
            {
                std::lock_guard<std::mutex> guard(state);
                if (packet.dma_input) ++counters.dma_inputs;
                else ++counters.staged_inputs;
                if (packet.second_size) ++counters.wrapped_packets;
            }
            return transfer(packet.first, packet.first_size, packet.second, packet.second_size,
                            image.width, image.height);
        };
        return MppEncoderManager::getInstance().encodeJpegTo(channel, image, q, send);
    }

    template<typename Send>
    bool sync_send(Send send) {
        if (fd < 0 || !drain(2000)) return false;
        try {
            if (send()) return true;
        } catch (...) {
            std::lock_guard<std::mutex> guard(state);
            ++counters.errors;
            throw;
        }
        std::lock_guard<std::mutex> guard(state);
        ++counters.errors;
        return false;
    }

    void run() {
        std::unique_lock<std::mutex> guard(state);
        for (;;) {
            changed.wait(guard, [&] { return stopping || next.has_value(); });
            if (!next) break;
            Job job = std::move(*next);
            next.reset();
            counters.pending = false;
            counters.busy = true;
            guard.unlock();

            std::exception_ptr failure;
            try {
                if (!encode(job.image, job.quality))
                    throw std::runtime_error("Asynchronous USB preview could not encode or send a frame");
            } catch (...) {
                failure = std::current_exception();
            }
            // Drop the DMA lease before signaling flush, even after a failed write.
            job.image = ImageBuffer{};
            guard.lock();
            counters.busy = false;
            if (failure) {
                ++counters.errors;
                error = failure;
                if (next) {
                    next.reset();
                    counters.pending = false;
                    ++counters.superseded;
                }
            }
            changed.notify_all();
        }
    }

    bool drain(int ms) {
        if (!worker.joinable()) return true;
        std::unique_lock<std::mutex> guard(state);
        if (!changed.wait_for(guard, std::chrono::milliseconds(ms),
                              [&]{ return !next && !counters.busy; })) return false;
        if (error) std::rethrow_exception(error);
        return true;
    }

    void stop() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> guard(state);
            stopping = true;
        }
        changed.notify_all();
        worker.join();
        error = nullptr;
        stopping = false;
    }
};

DisplayUSB::DisplayUSB(int jpeg_quality, int mpp_channel)
    : m_impl(std::make_unique<Impl>(jpeg_quality, mpp_channel)) {}

DisplayUSB::~DisplayUSB() { release(); }

bool DisplayUSB::init(int jpeg_quality, int mpp_channel) {
    auto& s = *m_impl;
    std::lock_guard<std::mutex> guard(s.producer);
    s.stop();
    if (s.fd < 0) s.fd = open_stream();
    if (s.channel >= 0 && s.preferred != mpp_channel) {
        MppEncoderManager::getInstance().releaseDedicatedChannel(s.channel);
        s.channel = -1;
    }
    s.quality = visiong::mpp::clamp_quality(jpeg_quality);
    s.preferred = mpp_channel;
    return true;
}

bool DisplayUSB::display(const ImageBuffer& image) {
    auto& s = *m_impl;
    std::lock_guard<std::mutex> guard(s.producer);
    return image.is_valid() && s.sync_send([&] { return s.encode(image, s.quality); });
}

bool DisplayUSB::send_jpeg(const void* data, size_t size, uint32_t width, uint32_t height) {
    auto& s = *m_impl;
    std::lock_guard<std::mutex> guard(s.producer);
    return s.sync_send([&] { return s.transfer(data, size, nullptr, 0, width, height); });
}

bool DisplayUSB::submit(const ImageBuffer& image, bool copy) {
    auto& s = *m_impl;
    std::lock_guard<std::mutex> guard(s.producer);
    if (s.fd < 0 || !image.is_valid()) return false;

    visiong::QueuedFrame frame(image, copy);
    std::optional<Impl::Job> replaced;
    {
        std::lock_guard<std::mutex> lock(s.state);
        if (s.error) std::rethrow_exception(s.error);
        if (!s.worker.joinable()) s.worker = std::thread(&Impl::run, &s);
        if (s.next) {
            replaced = std::move(s.next);
            ++s.counters.superseded;
        }
        s.next = Impl::Job{std::move(frame.image), s.quality};
        ++s.counters.submitted;
        if (frame.copied) ++s.counters.queue_copies;
        s.counters.pending = true;
    }
    s.changed.notify_one();
    return true;
}

bool DisplayUSB::flush(int timeout_ms) {
    if (timeout_ms < 0) throw std::invalid_argument("USB flush timeout must be non-negative");
    std::lock_guard<std::mutex> guard(m_impl->producer);
    return m_impl->drain(timeout_ms);
}

DisplayUSBStats DisplayUSB::stats() const {
    std::lock_guard<std::mutex> guard(m_impl->state);
    return m_impl->counters;
}

void DisplayUSB::release() {
    auto& s = *m_impl;
    std::lock_guard<std::mutex> guard(s.producer);
    s.stop();
    if (s.channel >= 0) {
        MppEncoderManager::getInstance().releaseDedicatedChannel(s.channel);
        s.channel = -1;
    }
    if (s.fd >= 0) {
        ::close(s.fd);
        s.fd = -1;
    }
}

bool DisplayUSB::is_initialized() const {
    std::lock_guard<std::mutex> guard(m_impl->producer);
    return m_impl->fd >= 0;
}

int DisplayUSB::get_mpp_channel() const {
    return m_impl->channel;
}

int DisplayUSB::quality() const {
    std::lock_guard<std::mutex> guard(m_impl->producer);
    return m_impl->quality;
}

void DisplayUSB::set_quality(int value) {
    std::lock_guard<std::mutex> guard(m_impl->producer);
    m_impl->quality = visiong::mpp::clamp_quality(value);
}

bool DisplayUSB::read_command(std::string& line) {
    if (service_fd() < 0) return false;
    static std::mutex mutex;
    static std::string pending;
    static bool discarding = false;
    std::lock_guard<std::mutex> guard(mutex);
    constexpr size_t max_length = 4096;
    auto newline = pending.find('\n');
    if (newline == std::string::npos) {
        pollfd input{STDIN_FILENO, POLLIN, 0};
        if (poll(&input, 1, 0) <= 0 || !(input.revents & POLLIN)) return false;
        char data[1024];
        const ssize_t count = ::read(STDIN_FILENO, data, sizeof(data));
        if (count <= 0) return false;
        pending.append(data, static_cast<size_t>(count));
        newline = pending.find('\n');
    }
    if (newline == std::string::npos) {
        if (pending.size() > max_length) {
            pending.clear();
            discarding = true;
        }
        return false;
    }
    const bool valid = !discarding && newline <= max_length;
    discarding = false;
    if (valid) {
        line.assign(pending, 0, newline);
        if (!line.empty() && line.back() == '\r') line.pop_back();
    }
    pending.erase(0, newline + 1);
    return valid;
}
