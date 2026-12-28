// SPDX-License-Identifier: LGPL-3.0-or-later
// Host-only. c++ -std=c++17 -Isrc scripts/check_isp_geometry.cpp -o /tmp/check-isp && /tmp/check-isp
#include "core/internal/isp_crop.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

using visiong::camera::centered_crop;
using visiong::camera::same_rect;

int main() {
    constexpr v4l2_rect square{0, 0, 640, 640};
    for (int side : {320, 480, 640})
        assert(same_rect(centered_crop(square, side, side, side, side, true), square));
    assert(same_rect(centered_crop(square, 320, 180, 320, 320, true), {0, 140, 640, 360}));
    assert(same_rect(centered_crop(square, 320, 240, 320, 320, true), {0, 80, 640, 480}));
    constexpr v4l2_rect source{0, 0, 1920, 1080};
    assert(same_rect(centered_crop(source, 640, 480, 864, 480, true), {240, 0, 1440, 1080}));
    assert(same_rect(centered_crop(source, 640, 640, 1152, 640, true), {420, 0, 1080, 1080}));
    assert(same_rect(centered_crop(source, 960, 360, 960, 540, true), {0, 180, 1920, 720}));
    assert(same_rect(centered_crop(source, 640, 360, 640, 360, true), source));
    assert(same_rect(centered_crop(source, 640, 480, 640, 480, false), source));
    assert(same_rect(centered_crop(source, 640, 480, 640, 640, false), {0, 134, 1920, 810}));
    assert(!centered_crop(source, 0, 480, 640, 480, true).width);
    assert(!centered_crop(source, 640, 1200, 640, 1200, true).width);

    using visiong::camera::roi_bounds;
    constexpr v4l2_rect edge{1280, 600, 640, 480};
    assert(same_rect(roi_bounds(source, {1280, 600, 640, 480}), edge));
    assert(same_rect(centered_crop(edge, 224, 224, 400, 224, true), {1360, 600, 480, 480}));
    assert(same_rect(centered_crop(edge, 320, 240, 432, 240, true), edge));
    assert(!roi_bounds(source, {-2, 0, 160, 120}).width);
    assert(!roi_bounds(source, {0, 1, 160, 120}).width);
    assert(!roi_bounds(source, {1, 0, 160, 120}).width);
    assert(!roi_bounds(source, {0, 0, 159, 120}).width);
    assert(!roi_bounds(source, {0, 0, 160, 0}).width);
    assert(!roi_bounds(source, {1282, 600, 640, 480}).width);
    assert(!roi_bounds(source, {1280, 602, 640, 480}).width);
    assert(!roi_bounds(edge, {0, 0, 640, 480}).width);
    assert(!roi_bounds(source, {2147483646, 0, 2147483646, 120}).width);
    assert(!roi_bounds(source, {0, 2147483646, 160, 2147483646}).width);

    int checks = 0;
    for (unsigned w = 32; w <= 1920; w += 16) {
        for (unsigned h = 32; h <= 1080; h += 2) {
            const auto r = centered_crop(source, w, h, 1920, 1080, true);
            assert(!(r.width & 1) && !(r.height & 1) && !(r.left & 1) && !(r.top & 1));
            assert(r.left >= 0 && r.top >= 0);
            assert(r.width >= w && r.height >= h);
            assert(r.left + r.width <= source.width && r.top + r.height <= source.height);
            assert(std::abs(int(2*r.left + r.width) - 1920) <= 2);
            assert(std::abs(int(2*r.top + r.height) - 1080) <= 2);
            assert(r.width == 1920 || r.height == 1080);
            assert(std::abs(int(r.width*h) - int(r.height*w)) <= int(std::max(w,h)));
            ++checks;
        }
    }
    // Known pattern: identify the retained center and both excluded margins.
    std::vector<unsigned char> bars(1920);
    for (int x = 0; x < 1920; ++x)
        bars[x] = (x < 240 || x >= 1680) ? 255 : static_cast<unsigned char>((x-240)/180);
    const auto r = centered_crop(source, 640, 480, 864, 480, true);
    for (int x = 0; x < 640; ++x) {
        const auto source_x = r.left + (2*x+1) * r.width / (640*2);
        assert(bars[source_x] == x/80);
    }
    std::printf("PASS %d geometry combinations and center pattern\n", checks);
}
