// SPDX-License-Identifier: LGPL-3.0-or-later
#include "core/internal/blob_bounds.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(0x1106);
    int cases = 0;
    for (int w : {1, 3, 15, 16, 31, 63, 64, 65, 127, 128, 129, 318, 640}) {
        for (int h : {1, 2, 7, 18, 39}) {
            for (int pitch : {w, w + 1, w + 15}) {
                for (int trials = 0; trials < 48; ++trials) {
                    std::vector<uint8_t> data(size_t(h - 1) * pitch + w, 0xff);
                    for (int y = 0; y < h; ++y)
                        std::fill_n(data.data() + y * pitch, w, 0);
                    for (int i = 0; i < trials; ++i)
                        data[(rng() % h) * pitch + rng() % w] = uint8_t(rng() % 255 + 1);
                    auto box = visiong::analysis::active_blocks(data.data(), w, h, pitch);
                    assert(box.empty() == (trials == 0));
                    assert(box.left >= 0 && box.top >= 0 && box.right <= w && box.bottom <= h);
                    for (int y = 0; y < h; ++y) {
                        for (int x = 0; x < w; ++x) {
                            if (!data[y * pitch + x]) continue;
                            assert(x >= box.left && x < box.right && y >= box.top && y < box.bottom);
                        }
                    }
                    ++cases;
                }
            }
        }
    }
    std::printf("PASS %d mask bounds with poisoned row padding\n", cases);
}
