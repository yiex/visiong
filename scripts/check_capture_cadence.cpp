// SPDX-License-Identifier: LGPL-3.0-or-later
#include "core/internal/capture_cadence.h"
#include <cassert>
#include <cmath>
#include <cstdio>

int main() {
    using visiong::camera::CaptureCadence;
    CaptureCadence c;
    assert(c.fps() == 0 && !c.dequeued() && !c.gaps());
    uint32_t seq = 0xfffffff0;
    uint64_t t = 1000000;
    for (int period : {16667, 40000, 33333, 22222, 11111, 16667}) {
        for (int i = 0; i < 500; ++i)
            c.record(seq++, t += period);
        assert(std::abs(c.fps() - 1e6 / period) < 1e-8);
        assert(c.gaps() == 0);
    }
    assert(c.dequeued() == 3000);
    seq += 3;
    c.record(seq++, t += 66668);
    assert(c.gaps() == 3 && c.fps() < 55);
    c.record(seq++, t);
    assert(c.fps() == 0);
    c.record(seq++, 0);
    c.record(seq++, 10000);
    assert(c.fps() == 0);
    c.record(seq++, 30000);
    assert(c.fps() == 50);
    c.record(0, 50000);
    assert(c.gaps() == 3 && c.fps() == 0);
    c.record(1, 70000);
    c.record(1, 100000);
    assert(c.fps() == 0);
    std::puts("PASS DQBUF rate changes, sequence wrap, gaps, resets and invalid timestamps");
}
