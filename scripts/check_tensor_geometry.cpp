// SPDX-License-Identifier: LGPL-3.0-or-later
// c++ -std=c++17 -Isrc scripts/check_tensor_geometry.cpp -o /tmp/check-tensor && /tmp/check-tensor
#include "npu/internal/letterbox.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>

using visiong::fit_rgb_tensor;

int main() {
    const auto a = fit_rgb_tensor(640, 480, 640, 640);
    assert(a.rect() == std::make_tuple(0, 80, 640, 480));
    const auto b = fit_rgb_tensor(448, 480, 640, 640);
    assert(b.rect() == std::make_tuple(22, 0, 596, 640));
    const auto c = fit_rgb_tensor(480, 480, 640, 640);
    assert(c.covers(640, 640));
    assert(fit_rgb_tensor(640, 478, 640, 640).y == 81);
    int checked = 0;
    for (int w = 15; w <= 1920; w += 7) {
        for (int h = 16; h <= 1080; h += 5) {
            for (int side : {224, 320, 640, 960}) {
                const double scale = double(side) / std::max(w, h);
                if (std::min(w, h) * side < 2 * std::max(w, h)) {
                    bool failed = false;
                    try { (void)fit_rgb_tensor(w, h, side, side); }
                    catch (const std::invalid_argument&) { failed = true; }
                    assert(failed);
                    continue;
                }
                const auto g = fit_rgb_tensor(w, h, side, side);
                assert(std::abs(scale - g.scale) < 0.00001);
                assert(g.w >= 2 && g.h >= 2 && ((g.w | g.h) & 1) == 0);
                assert(g.x >= 0 && g.y >= 0);
                assert(g.w + 2 * g.x == side && g.h + 2 * g.y == side);
                assert(g.w == side || g.h == side);
                assert(std::abs(w * scale - g.w) < 2 && std::abs(h * scale - g.h) < 2);
                ++checked;
            }
        }
    }
    for (int w : {-1, 0, 1, std::numeric_limits<int>::max()}) {
        bool failed = false;
        try { (void)fit_rgb_tensor(w, 480, 640, 640); }
        catch (const std::invalid_argument&) { failed = true; }
        assert(failed);
    }
    std::printf("PASS %d letterbox combinations\n", checked);
}
