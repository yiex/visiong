# SPDX-License-Identifier: LGPL-3.0-or-later
"""RV1106. Check RVE operations without a lit scene, compare checksums and scratch memory."""
import gc
import json
import os
import signal
import sys
import time
import zlib

import numpy as np
import visiong as vg

from bench_camera_isp import cma_used


def irqs():
    with open('/proc/interrupts') as source:
        return next(int(r.split()[1]) for r in source if r.rstrip().endswith(' rve'))


def bench(width, height, loops):
    yy, xx = np.arange(height, dtype=np.uint16)[:, None], np.arange(width, dtype=np.uint16)[None, :]
    pattern = ((xx * 3 + yy * 5 + (xx ^ yy) % 17) & 255).astype(np.uint8)
    image = vg.ImageBuffer.from_numpy(pattern, 'gray8')
    engine = vg.IVE()
    allocated = cma_used()
    raw = engine.threshold(image, 123)
    assert raw.data == ((pattern > 123) * np.uint8(255)).tobytes()
    first = cma_used() - allocated
    del raw

    def chain():
        a = engine.threshold(image, 123)
        b = engine.dilate(a, 3)
        c = engine.erode(b, 3)
        hist = engine.hist(c)
        return c, hist

    c, counts = chain()
    assert sum(counts) == width * height and counts[0] + counts[255] == width * height
    ref = c.data
    assert len(ref) == width * height and counts[0] == ref.count(b'\0')
    del c
    gc.collect()
    warm = cma_used()
    start_irq = irqs()
    cpu = time.process_time()
    start = time.monotonic()
    for _ in range(loops):
        result, hist = chain()
        assert counts == hist
        del result
    us = int((time.monotonic() - start) * 1e6 / loops)
    cpu_us = int((time.process_time() - cpu) * 1e6 / loops)
    interrupts = irqs() - start_irq
    assert interrupts >= 4 * loops, interrupts
    assert cma_used() - warm <= 4
    sample = engine.threshold(image, 150)
    view = sample.luma_view() if hasattr(sample, 'luma_view') else sample.to_numpy()
    frozen = sample.data
    del sample
    count = min(12, 4000000 // (width * height))
    held = [engine.threshold(image, 50 + i * 10) for i in range(count)]
    leased = cma_used() - warm
    assert view.tobytes() == frozen
    for i, frame in enumerate(held):
        assert frame.data == ((pattern > (i * 10 + 50)) * np.uint8(255)).tobytes()
    del frame, held, view
    assert chain()[0].data == ref
    row = dict(size=[width, height], loops=loops, wall_us=us, cpu_us=cpu_us, irq=interrupts,
               threshold_kib=first, chain_kib=warm - allocated, pinned_extra_kib=leased,
               crc='%08x' % zlib.crc32(ref), white=counts[255])
    if hasattr(engine, 'stats'):
        row['stats'] = engine.stats()
        if os.getenv('VISIONG_IVE_DMA') != '0':
            assert row['stats']['gray_inputs_dma'] >= loops * 3
            assert row['stats']['gray_outputs_dma'] >= loops * 3
            if count > 3:
                assert row['stats']['pool_exhausted'] >= count - 2
        else:
            assert not row['stats']['gray_outputs_dma']
    print('RESULT', json.dumps(row), flush=True)


if __name__ == '__main__':
    signal.alarm(80)
    for spec in sys.argv[1:] or ['640x480']:
        w, h = map(int, spec.split('x'))
        bench(w, h, int(os.getenv('VG_IVE_N', 40)))
