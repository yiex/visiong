// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <tuple>

namespace visiong {

struct Letterbox {
    int x, y, w, h;
    float scale;
    bool covers(int width, int height) const { return w == width && h == height; }
    std::tuple<int, int, int, int> rect() const { return {x, y, w, h}; }
};

// Keep the even sizes used by the RGA path. Round the center exactly once,
// including when padding starts at an odd RGB pixel. Both RGA and the decoder
// must use these same offsets. Rational products avoid losing two pixels to
// float rounding when the scaled dimension should equal the model dimension.
inline Letterbox fit_rgb_tensor(int w, int h, int dst_w, int dst_h) {
    if (w < 2 || h < 2 || dst_w < 2 || dst_h < 2)
        throw std::invalid_argument("NPU image or ROI must be at least 2x2");
    const int scaled_w = static_cast<int>(std::min<int64_t>(dst_w, int64_t(w) * dst_h / h)) & ~1;
    const int scaled_h = static_cast<int>(std::min<int64_t>(dst_h, int64_t(h) * dst_w / w)) & ~1;
    if (!scaled_w || !scaled_h) throw std::invalid_argument("NPU ROI is too narrow for the model");
    return {(dst_w - scaled_w) / 2, (dst_h - scaled_h) / 2, scaled_w, scaled_h,
            std::min(float(dst_w) / w, float(dst_h) / h)};
}

} // namespace visiong
