// SPDX-License-Identifier: LGPL-3.0-or-later
// Host I2C report replay. All opens target a dummy descriptor.
#include "visiong/modules/Touch.h"
#include "modules/internal/display_geometry.h"
#include <array>
#include <cassert>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace {
constexpr int fd = 7777;
std::array<unsigned char, 65536> registers;
int reg = -1;
bool drop = false;
int ack = 0;
}

extern "C" {
int __wrap_open(const char* path, int, ...) {
    assert(!std::strcmp(path, "mock"));
    return fd;
}
int __wrap_ioctl(int f, unsigned long, ...) { assert(f == fd); return 0; }
int __wrap_close(int f) { assert(f == fd); return 0; }
ssize_t __wrap_read(int f, void* data, size_t n) {
    assert(f == fd && reg >= 0 && reg + n <= registers.size());
    if (drop) return -1;
    std::memcpy(data, registers.data() + reg, n);
    return n;
}
ssize_t __wrap___read_chk(int f, void* data, size_t n, size_t cap) {
    assert(n <= cap);
    return __wrap_read(f, data, n);
}
ssize_t __wrap_write(int f, const void* data, size_t n) {
    assert(f == fd && n > 0 && n <= 3);
    auto p = static_cast<const unsigned char*>(data);
    reg = n == 1 ? p[0] : (p[0] << 8) + p[1];
    if (n == 3) {
        assert(reg == 0x814e && p[2] == 0);
        ++ack;
        registers[reg] = 0;
    }
    return n;
}
}

int main() {
    const auto fit = visiong::DisplayGeometry::fit(640,360,320,240);
    assert(fit.w == 320 && fit.h == 180 && fit.y == 30);
    assert(fit.map(0,29) == std::make_pair(-1,-1));
    assert(fit.map(0,30) == std::make_pair(0,0));
    assert(fit.map(160,120) == std::make_pair(320,180));
    assert(fit.map(319,209) == std::make_pair(638,358));
    assert(fit.map(160,210) == std::make_pair(-1,-1));
    const auto portrait = visiong::DisplayGeometry::fit(240,320,320,240);
    assert(portrait.x == 70 && portrait.w == 180 && portrait.map(160,120) == std::make_pair(120,160));
    assert(portrait.map(-1,120) == std::make_pair(-1,-1));
    registers[0xa8] = 0x11;
    FT6336U_Touch ft("mock", 0x38);
    registers[2] = 2;
    registers[3] = 0x80;
    registers[4] = 20;
    registers[5] = 0x11;
    registers[6] = 44;
    registers[9] = 0x40;
    auto t = ft.read();
    assert(t.size() == 1 && t[0].x == 19 && t[0].y == 20);
    registers[9] = 0;
    assert(ft.read().size() == 2);
    ft.configure_geometry(240, 320, 90);
    t = ft.read();
    assert(t[0].x == 300 && t[0].y == 219);
    ft.configure_geometry(240, 320, 0);
    registers[4] = 250;
    assert(ft.read()[0].x == 239);
    registers[2] = 0;
    assert(!ft.is_pressed() && !ft.sample_cancelled());
    registers[2] = 3;
    assert(ft.read().empty() && ft.sample_cancelled());
    registers[2] = 1;
    registers[3] = 0xc0;
    assert(ft.read().empty() && ft.sample_cancelled());
    drop = true;
    assert(!ft.is_pressed() && ft.sample_cancelled());
    drop = false;

    GT911_Touch gt("mock", 0x5d, 320, 240, false);
    registers[0x814e] = 0x01;
    assert(!gt.is_pressed() && ack == 0);
    registers[0x814e] = 0x82;
    registers[0x8150] = 43;
    registers[0x8151] = 1;
    registers[0x8152] = 128;
    registers[0x8158] = 10;
    assert(gt.is_pressed() && ack == 1);
    t = gt.read();
    assert(t.size() == 2 && t[0].x == 299 && t[0].y == 128 && t[1].x == 10 && ack == 1);
    registers[0x814e] = 0x80;
    assert(!gt.is_pressed() && !gt.sample_cancelled() && ack == 2);
    registers[0x814e] = 0x86;
    assert(gt.read().empty() && gt.sample_cancelled() && ack == 3);
    registers[0x814e] = 0x81;
    assert(gt.is_pressed() && !gt.sample_cancelled());
    std::this_thread::sleep_for(std::chrono::milliseconds(170));
    assert(!gt.is_pressed() && gt.sample_cancelled());
    bool caught = false;
    try { gt.configure_geometry(320, 240, 45); }
    catch (const std::invalid_argument&) { caught = true; }
    assert(caught);
    std::cout << "PASS FT6336U + GT911 report replay\n";
}
