// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

// Coordinates are relative to a Detection's box. Runs are sorted by row
// then x and have an exclusive right edge. Only copy_mask expands them.
struct SegmentMask {
    struct Run { uint16_t y, left, right; };
    int width, height;
    std::vector<Run> runs;
    size_t area = 0;

    SegmentMask(int w, int h) : width(w), height(h) {}
    void append(int y, int a, int b) {
        if (!runs.empty() && runs.back().y == y && runs.back().right == a)
            runs.back().right = uint16_t(b);
        else
            runs.push_back({uint16_t(y), uint16_t(a), uint16_t(b)});
        area += size_t(b - a);
    }
};
