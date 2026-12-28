// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <endian.h>
#include <mutex>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/uio.h>

namespace visiong::usb {

// Service frame header and up to two borrowed spans of an MPP output ring.
// The service adds the VGJ1 header when the host pulls a frame.
inline bool write_frame(int fd, const void* first, size_t n, const void* second, size_t m,
                        uint32_t width, uint32_t height, int timeout_ms = 500) {
    constexpr size_t limit = 4 * 1024 * 1024;
    const auto* a = static_cast<const unsigned char*>(first);
    const auto* b = static_cast<const unsigned char*>(second);
    auto at = [&](size_t i) { return i < n ? a[i] : b[i - n]; };
    if ((n && !a) || (m && !b) || n > limit || m > limit - n ||
        n + m < 4 || at(0) != 0xff || at(1) != 0xd8 ||
        at(n + m - 2) != 0xff || at(n + m - 1) != 0xd9) {
        throw std::invalid_argument("Expected a complete JPEG of at most 4 MiB.");
    }
    uint32_t header[] = {htole32(static_cast<uint32_t>(n + m)), htole32(width), htole32(height)};
    iovec parts[] = {{header, sizeof(header)}, {const_cast<void*>(first), n}, {const_cast<void*>(second), m}};
    msghdr msg{};
    msg.msg_iov = parts;
    msg.msg_iovlen = m ? 3 : 2;

    // Several instances can share a single stream. Never interleave short writes.
    using namespace std::chrono;
    static std::timed_mutex stream_mutex;
    const auto deadline = steady_clock::now() + milliseconds(timeout_ms);
    std::unique_lock<std::timed_mutex> lock(stream_mutex, std::defer_lock);
    if (!lock.try_lock_until(deadline)) return false;
    bool started = false;
    while (msg.msg_iovlen) {
        const auto left = duration_cast<milliseconds>(deadline - steady_clock::now()).count();
        if (left <= 0) {
            if (!started) return false;
            break;
        }
        const ssize_t sent = sendmsg(fd, &msg, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (sent < 0 && errno == EINTR) continue;
        if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd sock{fd, POLLOUT, 0};
            int rc = poll(&sock, 1, static_cast<int>(left));
            if ((rc < 0 && errno == EINTR) || rc == 0 || (sock.revents & POLLOUT)) continue;
            break;
        }
        if (sent <= 0) break;
        started = true;
        size_t consumed = static_cast<size_t>(sent);
        while (msg.msg_iovlen && consumed >= msg.msg_iov->iov_len) {
            consumed -= msg.msg_iov->iov_len;
            ++msg.msg_iov;
            --msg.msg_iovlen;
        }
        if (consumed && msg.msg_iovlen) {
            auto& part = *msg.msg_iov;
            part.iov_base = static_cast<unsigned char*>(part.iov_base) + consumed;
            part.iov_len -= consumed;
        }
    }
    if (!msg.msg_iovlen) return true;
    // After a partial packet the receiver cannot resynchronize on this socket.
    shutdown(fd, SHUT_WR);
    throw std::runtime_error("VisionG USB preview stream stalled or disconnected.");
}

} // namespace visiong::usb
