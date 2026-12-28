# SPDX-License-Identifier: LGPL-3.0-or-later
"""Repeatable RV1106 color conversion and OpenMV-style tracking workload."""
import json
import os
import signal
import sys
import time
import zlib

import numpy as np
import visiong as vg

from bench_camera_isp import cma_used, rga_count
from check_ive_chain import irqs


def pattern(w, h):
    y = np.full((h, w), 80, dtype=np.uint8)
    uv = np.full((h // 2, w // 2, 2), 128, dtype=np.uint8)
    for offset, (luma, u, v) in enumerate([(81, 90, 240), (145, 54, 34), (41, 240, 110)]):
        x = (w * (offset + 1) // 8) & ~1
        width = (w // 10) & ~1
        top = (h * (offset + 2) // 12) & ~1
        high = (h // 3) & ~1
        y[top:top + high, x:x + width] = luma
        uv[top//2:(top+high)//2, x//2:(x+width)//2] = (u, v)
    prefix = y.tobytes()
    return (vg.ImageBuffer.from_bytes(prefix + uv.tobytes(), w, h, 'nv12'),
            vg.ImageBuffer.from_bytes(prefix + uv[:, :, ::-1].tobytes(), w, h, 'nv21'))


def boxes(img, morph=0):
    found = img.find_blobs([(60, 105, 120, 255, 50, 255), (145, 190, 120, 255, 50, 255)],
                           merge=False, erode_size=morph, dilate_size=morph)
    return [(b.x, b.y, b.w, b.h, b.cx, b.cy, b.pixels, b.code) for b in found]


def bench(w, h, n):
    nv12, nv21 = pattern(w, h)
    if os.getenv('VG_COLOR_FULL', '0') == '1':
        nv12.set_yuv_range('full')
        nv21.set_yuv_range('full')
    engine = vg.IVE()
    direct = nv21.to_dma()
    before = cma_used()
    reference = engine.yuv_to_hsv(nv12).data
    assert len(reference) == w * h * 3
    assert engine.yuv_to_hsv(direct).data == reference
    expected = boxes(nv12)
    assert expected and expected == boxes(direct)
    print('DATA reference', hex(zlib.crc32(reference)), expected, flush=True)
    for op, func in [('hsv', engine.yuv_to_hsv), ('blobs', boxes),
                     ('open', lambda frame: boxes(frame, 3))]:
        for fmt, frame in [('nv12', nv12.to_dma()), ('nv21', direct)]:
            ref = func(frame)
            if op == 'hsv':
                ref = ref.data
            init = engine.stats()
            rga, rve = rga_count(), irqs()
            cpu = time.process_time()
            start = time.monotonic()
            for _ in range(n):
                func(frame)
            wall = (time.monotonic()-start) * 1e6/n
            cpu = (time.process_time()-cpu) * 1e6/n
            delta = {k: v-init[k] for k, v in engine.stats().items() if v != init[k]}
            row = dict(size=[w, h], op=op, fmt=fmt, n=n, us=round(wall), cpu_us=round(cpu),
                       yuv_range=getattr(frame, 'yuv_range', 'limited'),
                       rga=rga_count()-rga, rve=irqs()-rve, transfers=delta, cma_kib=cma_used()-before)
            print('RESULT', json.dumps(row), flush=True)
            assert row['rve'] >= n and not row['rga']
            if op == 'hsv':
                assert ref == reference
            else:
                assert ref == func(frame) and (op == 'open' or ref == expected)


if __name__ == '__main__':
    signal.alarm(60)
    for size in sys.argv[1:] or ['640x480']:
        w, h = map(int, size.split('x'))
        bench(w, h, int(os.getenv('VG_COLOR_N', '25')))
