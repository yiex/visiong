# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verify the ISP to RVE path on the same frame, without saving camera data."""
import gc
import json
import os
import signal
import sys
import time

import numpy as np
import visiong as vg

from bench_camera_isp import rga_count
from check_ive_chain import irqs


def run(spec, count):
    size, fmt, path = spec.split(':')
    w, h = (int(v) for v in size.split('x'))
    ive = vg.IVE()
    before = ive.stats()
    camera = vg.Camera(w, h, fmt, isp_path=path)
    try:
        camera.skip(15)
        rga = rga_count()
        irq = irqs()
        masks = []
        for n in range(10):
            frame = camera.snapshot()
            gray = frame.luma()
            value = 5 * n + 2
            mask = ive.threshold(gray, value)
            assert gray.data == frame.luma_view().tobytes()
            expected = ((frame.luma_view() > value) * np.uint8(255)).tobytes()
            assert mask.data == expected, (spec, n)
            if n == 0:
                masks.append((mask, expected))
            del frame, gray, mask
        camera.snapshot_latest()
        camera.skip(4)
        start_info = camera.capture_info()
        cpu = time.process_time()
        then = time.monotonic()
        for n in range(count):
            frame = camera.snapshot()
            gray = frame.luma()
            a = ive.threshold(gray, 24)
            b = ive.dilate(a)
            del a
            c = ive.erode(b)
            hist = ive.hist(c)
            assert sum(hist) == w*h
            del b, c, gray, frame
        dt = time.monotonic() - then
        cpu = time.process_time() - cpu
        info = camera.capture_info()
        delta = {k: v - before[k] for k, v in ive.stats().items()}
        sensor_dt = (info['timestamp_us'] - start_info['timestamp_us']) / 1e6
        frames = info['sequence'] - start_info['sequence']
        row = dict(mode=spec, size=[w, h], n=count, fps=round(count / dt, 2),
                   captured_fps=round(frames / sensor_dt, 2), skipped=frames - count,
                   cpu_ms=round(cpu * 1000 / count, 3), rga=rga_count() - rga,
                   rve=irqs() - irq, imports=info['dma_imports'], exports=info['dma_exports'],
                   copies=info['cpu_copies'], errors=info['damaged'] + info['requeue_errors'],
                   stride=info['stride'], transfers=delta)
        print('RESULT', json.dumps(row), flush=True)
        assert not row['errors'] and not row['rga'] and row['rve'] >= 4*count + 10
        if os.getenv('VISIONG_CAMERA_DMA') == 'import':
            assert info['dma_imports'] == info['buffers']
        if info['dma_imports'] and info['stride'] == (w + 15) // 16 * 16:
            assert not row['copies'] and not delta['gray_inputs_copied']
            assert not delta['gray_outputs_copied']
        framed = camera.snapshot()
        y = framed.luma()
        pixels = framed.luma_view().tobytes()
        del framed
    finally:
        camera.release()
    gc.collect()
    assert y.data == pixels and all(image.data == ref for image, ref in masks)


if __name__ == '__main__':
    signal.alarm(90)
    for item in sys.argv[1:] or ['640x480:gray:self', '640x480:gray:main', '1280x720:yuv:main']:
        run(item, int(os.getenv('VG_IVE_N', 60)))
    print('PASS camera to IVE, reference, retention and close')
