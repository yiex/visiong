// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace visiong {

// RGB and YUV both use the same even destination. Keep input hit testing
// exactly aligned with the pixels copied to the framebuffer.
struct DisplayGeometry {
    int x, y, w, h, source_w, source_h;
    static DisplayGeometry fit(int width, int height, int screen_w, int screen_h) {
        if (width < 1 || height < 1 || screen_w < 2 || screen_h < 2)
            throw std::invalid_argument("Invalid display or source dimensions");
        const int w = int(std::min<int64_t>(screen_w, int64_t(width)*screen_h/height)) & ~1;
        const int h = int(std::min<int64_t>(screen_h, int64_t(height)*screen_w/width)) & ~1;
        if (!w || !h) throw std::invalid_argument("Source too narrow to fit on the display");
        return {(screen_w-w)/2, (screen_h-h)/2, w, h, width, height};
    }

    std::pair<int,int> map(int tx, int ty) const {
        if (tx < x || ty < y || tx >= x+w || ty >= y+h) return {-1,-1};
        return {int(int64_t(tx-x)*source_w/w),int(int64_t(ty-y)*source_h/h)};
    }
};

} // namespace visiong
