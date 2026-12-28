// SPDX-License-Identifier: LGPL-3.0-or-later
// Host test, no target headers required.
#include "core/internal/pixel_layout.h"
#include <cassert>
#include <iostream>
#include <vector>

using namespace visiong;

int main() {
    size_t count = 0;
    for (int bpp : {8, 12, 16, 24, 32, 64})
    for (int w = 2; w < 256; w += 6)
    for (int h : {2, 6, 10, 16, 42, 100})
    for (int pad : {0, 2, 8, 16, 32})
    for (int extra : {0, 2, 6}) {
        PixelLayout raw(w,h,bpp,w,h), dma(w,h,bpp,w+pad,h+extra);
        std::vector<uint8_t> src(raw.compact_bytes), dst(raw.compact_bytes);
        std::vector<uint8_t> padded(dma.required_bytes + 32, 0xe7);
        for (size_t i=0; i<src.size(); ++i) src[i] = static_cast<uint8_t>((i*17+23)&255);
        copy_pixels(padded.data(), dma, src.data(), raw);
        for (size_t row=0; row<raw.rows+raw.chroma_rows; ++row) {
            size_t pos = (row < raw.rows ? row : row + extra) * dma.pitch;
            for (size_t col=0; col<raw.row_bytes; ++col)
                assert(padded[pos+col] == src[row*raw.row_bytes+col]);
            if (pad) assert(padded[pos+raw.row_bytes] == 0xe7);
        }
        assert(padded[dma.required_bytes] == 0xe7);
        copy_pixels(dst.data(), raw, padded.data(), dma);
        assert(dst == src);
        bool rejected = false;
        try { PixelLayout bad(w,h,bpp,w+pad,h+extra,dma.required_bytes-1); }
        catch (const std::length_error&) { rejected = true; }
        assert(rejected);
        ++count;
    }
    bool rejected = false;
    try { PixelLayout bad(640,481,12,640,482); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    std::cout << "PASS " << count << " pixel layouts, padding, bounds and compact roundtrips\n";
}
