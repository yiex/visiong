// SPDX-License-Identifier: LGPL-3.0-or-later
#include "npu/internal/tensor_rows.h"
#include <cassert>
#include <cstdio>
#include <limits>
#include <vector>

using visiong::TensorRows;

int main() {
    int tested = 0;
    constexpr size_t guard = 16;
    for (size_t w : {1, 7, 16, 43, 96}) for (size_t h : {1, 4, 13})
    for (size_t bpp : {1, 2, 3, 4, 12}) for (size_t planes : {1, 3, 6})
    for (size_t stride : {w, w + 3, (w + 15) & ~size_t(15)}) for (size_t vh : {h, h + 3}) {
        const size_t bytes = stride * vh * bpp * planes + 8;
        auto layout = TensorRows::image(w, h, stride, vh, bpp, planes, bytes);
        std::vector<uint8_t> src(layout.packed);
        for (size_t i = 0; i < src.size(); ++i) src[i] = (31 * i + 9) % 253;
        for (size_t count : {size_t(0), size_t(1), layout.packed / 2, layout.packed - 1, layout.packed})
        for (bool zero : {true, false}) {
            std::vector<uint8_t> actual(bytes + guard * 2, 255), expected = actual;
            if (zero) std::memset(expected.data() + guard, 0, bytes);
            for (size_t i = 0; i < count; ++i) {
                size_t p = i / (w * h * bpp), y = i / (w * bpp) % h, x = i % (w * bpp);
                expected[guard + (p * vh + y) * stride * bpp + x] = src[i];
            }
            layout.write(actual.data() + guard, count, zero, [&](void* out, size_t offset, size_t size) {
                assert(offset + size <= count);
                std::memcpy(out, src.data() + offset, size);
            });
            assert(actual == expected);
            ++tested;
        }
        try {
            layout.write(src.data(), layout.packed + 1, true, [](void*, size_t, size_t){});
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
    for (size_t bad : {size_t(0), std::numeric_limits<size_t>::max()}) {
        try {
            (void)TensorRows::image(2, 1, 2, 1, bad, 1, 99);
            assert(false);
        } catch (const std::length_error&) {}
    }
    try {
        (void)TensorRows::image(4, 4, 8, 4, 1, 2, 63);
        assert(false);
    } catch (const std::length_error&) {}
    std::printf("PASS %d strided tensor writes with guard bytes\n", tested);
}
