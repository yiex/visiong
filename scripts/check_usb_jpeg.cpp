// SPDX-License-Identifier: LGPL-3.0-or-later
// Host only. c++ -Isrc -std=c++17 -pthread scripts/check_usb_jpeg.cpp -o /tmp/vg-jpeg && /tmp/vg-jpeg
#include "modules/internal/usb_jpeg.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#include <unistd.h>

using visiong::usb::write_frame;
using Bytes = std::vector<unsigned char>;

void read_exact(int fd, void* dest, size_t size) {
    auto* p = static_cast<unsigned char*>(dest);
    while (size) {
        const auto n = recv(fd, p, size, 0);
        assert(n > 0);
        p += n;
        size -= n;
    }
}

int main() {
    int sock[2]{};
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, sock));
    int send_size = 4096;
    assert(!setsockopt(sock[0], SOL_SOCKET, SO_SNDBUF, &send_size, sizeof(send_size)));
    // Include splits inside SOI and EOI.
    const Bytes small = {255, 216, 42, 9, 3, 0, 255, 217};
    for (size_t cut = 0; cut <= small.size(); ++cut) {
        assert(write_frame(sock[0], small.data(), cut, small.data()+cut, small.size()-cut, 638, 478));
        uint32_t header[3];
        read_exact(sock[1], header, sizeof(header));
        assert(le32toh(header[0]) == small.size() && le32toh(header[1]) == 638 && le32toh(header[2]) == 478);
        Bytes frame(small.size());
        read_exact(sock[1], frame.data(), frame.size());
        assert(frame == small);
    }
    for (size_t n : {size_t(0), size_t(3), size_t(5), SIZE_MAX}) {
        try {
            write_frame(sock[0], small.data(), n, nullptr, 0, 1, 1);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
    const auto make = [](int color) {
        Bytes large(128 * 1024 + 1, color);
        large[0] = large[large.size()-2] = 255;
        large[1] = 216;
        large.back() = 217;
        return large;
    };
    const auto a = make(3), b = make(4);
    const auto send = [&](const Bytes& body) {
        for (unsigned i = 1; i <= 30; ++i) {
            const size_t split = 2345 * i;
            assert(write_frame(sock[0], body.data(), split, body.data()+split, body.size()-split, 320, 240, 2000));
        }
    };
    std::thread one(send, std::cref(a)), two(send, std::cref(b));
    int first = 0, second = 0;
    for (int i = 0; i < 60; ++i) {
        uint32_t header[3];
        read_exact(sock[1], header, sizeof(header));
        assert(le32toh(header[0]) == a.size());
        Bytes body(a.size());
        read_exact(sock[1], body.data(), body.size());
        first += body == a;
        second += body == b;
    }
    one.join();
    two.join();
    assert(first == 30 && second == 30);
    bool stalled = false;
    auto start = std::chrono::steady_clock::now();
    try { write_frame(sock[0], a.data(), a.size(), nullptr, 0, 320, 240, 40); }
    catch (const std::runtime_error&) { stalled = true; }
    assert(stalled && std::chrono::steady_clock::now() - start < std::chrono::seconds(2));
    char sink[1024];
    while (recv(sock[1], sink, sizeof(sink), 0) > 0) {}
    close(sock[0]);
    close(sock[1]);
    std::puts("PASS JPEG marker splits, 60 interleaved large sends and stalled peer");
}
