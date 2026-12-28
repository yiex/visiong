// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cassert>
#include "core/internal/gc2093_iq.h"
using namespace visiong::camera;
int main(int argc,char** argv) {
    assert(argc == 7);
    const auto* w=gc_window(argv[3]);
    assert(w);
    int x = std::stoi(argv[4]), y = std::stoi(argv[5]);
    assert(valid_gc_origin(*w, x, y));
    assert(!valid_gc_origin(*w, x+1, y));
    assert(!valid_gc_origin(*w, x, -2));
    assert(!valid_gc_origin(*w, 1922-w->width, y));
    auto data = gc_offset_iq(argv[1], argv[2], *w, x,y);
    std::ifstream ref(argv[6], std::ios::binary);
    std::vector<uint8_t> result{std::istreambuf_iterator<char>(ref), {}};
    assert(result == data);
}
