// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace visiong::analysis {

struct MaskBounds {
    int left, top, right, bottom;
    bool empty() const { return right <= left || bottom <= top; }
};

// Skip whole empty blocks. A conservative bound suffices for contour
// extraction. Never read past the active pixels or include row padding.
inline MaskBounds active_blocks(const uint8_t* mask, int width, int height, size_t stride) {
    MaskBounds bounds{width, height, 0, 0};
    for (int y = 0; y < height; ++y) {
        const auto* row = mask + size_t(y) * stride;
        int first = width, last = 0, x = 0;
#if defined(__ARM_NEON)
        for (; x <= width - 64; x += 64) {
            auto a = vorrq_u8(vld1q_u8(row + x), vld1q_u8(row + x + 16));
            auto b = vorrq_u8(vld1q_u8(row + x + 32), vld1q_u8(row + x + 48));
            const auto v = vorrq_u8(a, b);
            const auto any = vorr_u8(vget_low_u8(v), vget_high_u8(v));
            if (vget_lane_u64(vreinterpret_u64_u8(any), 0) != 0) {
                first = std::min(first, x);
                last = x + 64;
            }
        }
#endif
        for (; x < width; ++x) {
            if (!row[x]) continue;
            first = std::min(first, x);
            last = x + 1;
        }
        if (last) {
            bounds.left = std::min(bounds.left, first);
            bounds.right = std::max(bounds.right, last);
            bounds.top = std::min(bounds.top, y);
            bounds.bottom = y + 1;
        }
    }
    return bounds;
}

}  // namespace visiong::analysis
