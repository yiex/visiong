# SPDX-License-Identifier: LGPL-3.0-or-later
"""On-board regression for IVE handles and DMA frames outliving worker threads."""
import gc
import os
import signal
import threading
import time

import numpy as np
import visiong as vg

from bench_camera_isp import cma_used


def run():
    pattern = np.arange(320 * 240, dtype=np.uint8).reshape(240, 320)
    src = vg.ImageBuffer.from_numpy(pattern, 'gray8').to_dma()
    expected = [((pattern > t) * np.uint8(255)).tobytes() for t in (11, 77, 108, 129)]
    levels = [11, 77, 108, 129]
    main = vg.IVE()
    start = main.stats().copy()
    errors = []

    def in_threads(function, n):
        def invoke(index):
            try:
                function(index)
            except BaseException as e:
                errors.append(e)

        threads = [threading.Thread(target=invoke, args=(i,)) for i in range(n)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]

    def cycle():
        handles = []

        def create(_):
            engine = vg.IVE()
            mask = engine.threshold(src, levels[0])
            assert vg.IVE().stats() == engine.stats()
            handles.append((engine, mask.luma_view()))

        in_threads(create, 1)
        engine, view = handles.pop()
        # No TLS owner remains. Two GIL-free clients reuse one engine.
        assert engine.stats()['gray_inputs_dma'] == 1

        def reuse(i):
            for j in range(8):
                k = (i + j) % 4
                out = engine.threshold(src, levels[k])
                assert out.data == expected[k]
                assert engine.hist(out)[255] == expected[k].count(b'\xff')
                del out

        in_threads(reuse, 2)
        assert engine.stats()['gray_inputs_dma'] >= 17
        assert engine.threshold(src, levels[1]).data == expected[1]
        del engine
        gc.collect()
        assert view.tobytes() == expected[0]

    cycle()
    time.sleep(.05)
    fds = len(os.listdir('/proc/self/fd'))
    cma = cma_used()
    for _ in range(12):
        cycle()
    time.sleep(.05)
    assert main.stats() == start
    assert len(os.listdir('/proc/self/fd')) == fds
    assert cma_used() <= cma + 4, (cma, cma_used())
    print('PASS IVE thread hand-off, pinned views, concurrent calls, 13 cycles, stable FD/CMA')


if __name__ == '__main__':
    signal.alarm(45)
    run()
