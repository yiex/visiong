# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare native RVE and staged CSC, also using paired ISP outputs."""
import gc
import os
import signal
import sys
import time

import numpy as np
import visiong as vg
from bench_camera_isp import rga_count, cma_used
from bench_ive_color import pattern, boxes


def check_synthetic():
    engine = vg.IVE()
    direct = os.getenv('VISIONG_IVE_DMA') != '0'
    for w, h in [(66, 70), (318, 242), (640, 480), (1280, 720)]:
        both = pattern(w, h)
        nv12, nv21 = both
        for name, convert in [('hsv', engine.yuv_to_hsv), ('rgb', engine.yuv_to_rgb)]:
            for full in (True, False):
                for normalize in (False, True):
                    expected = convert(nv12, full_range=full, input_full_range=normalize).data
                    for image in both:
                        init = engine.stats()
                        result = convert(image.to_dma(), full_range=full, input_full_range=normalize)
                        stats = engine.stats()
                        assert result.data == expected
                        assert stats['csc_inputs_dma'] - init['csc_inputs_dma'] == int(
                            direct and image is nv21)
                        assert stats['csc_range_mapped'] - init['csc_range_mapped'] == int(
                            direct and image is nv21 and normalize)
                        assert result.is_dma == (name == 'hsv' and direct)
                        del result
        bgr = np.arange(w * h * 3, dtype=np.uint8).reshape(h, w, 3)
        source = vg.ImageBuffer.from_numpy(bgr, 'bgr888')
        for convert in (engine.rgb_to_yuv, engine.rgb_to_hsv):
            assert convert(source).data == convert(source.to_dma()).data
        frozen = engine.yuv_to_hsv(nv21.to_dma())
        view = frozen.to_numpy(copy=False)
        ref = frozen.data
        del frozen
        pinned = engine.yuv_to_hsv(nv12)
        assert not pinned.is_dma and view.tobytes() == ref
        assert not view.flags.writeable
        del pinned, view
        check = engine.yuv_to_hsv(nv21.to_dma())
        assert check.is_dma == direct
        if w >= 318:
            assert boxes(check) == boxes(nv12) == boxes(nv21.to_dma())
        del check
        print('PASS synthetic', w, h, 'NV12/NV21/BGR, range, pinned HSV, output reuse')


def check_pair(main_fmt, sub_fmt, n):
    engine = vg.IVE()
    cam = vg.Camera(640, 480, main_fmt, isp_path='main')
    try:
        cam.sub(640, 480, sub_fmt, isp_path='self')
        cam.skip(20)
        errors = []
        before = rga_count()
        for _ in range(n):
            a, b = cam.snapshots_sync(latest=True)
            info, sub = cam.capture_info(), cam.sub_capture_info()
            assert info['timestamp_us'] == sub['timestamp_us']
            if sub_fmt == 'nv21':
                a, b = b, a
            assert a.format == 'YUV420SP_VU' and b.format == 'YUV420SP'
            ya, vu = a.yuv_planes()
            yb, uv = b.yuv_planes()
            # Use sensor noise as a marker. The absolute scene brightness
            # and the presence of colored objects are deliberately irrelevant.
            def mae(x, y):
                return float(np.abs(x.astype(np.int16) - y.astype(np.int16)).mean())
            errors.append([mae(ya, yb), mae(vu, uv[:, :, ::-1]), mae(vu, uv)])
            data = a.data
            ref = vg.ImageBuffer.from_bytes(data, 640, 480, 'nv21')
            assert a.yuv_range == b.yuv_range == 'full'
            assert engine.yuv_to_hsv(a, input_full_range=False).data == engine.yuv_to_hsv(ref).data
            ref.set_yuv_range(a.yuv_range)
            assert engine.yuv_to_hsv(a).data == engine.yuv_to_hsv(ref).data
            assert engine.yuv_to_rgb(a).data == engine.yuv_to_rgb(ref).data
            del a, b, ya, yb, vu, uv
        values = [round(sum(row) / len(row), 4) for row in zip(*errors)]
        print('DATA sync', main_fmt, sub_fmt, 'MAE Y, swapped chroma, unchanged chroma', values)
        assert values[0] < 1 and values[1] < 1
        assert values[1] <= values[2] + .01 and rga_count() == before
    finally:
        cam.release()


if __name__ == '__main__':
    signal.alarm(70)
    check_synthetic()
    if '--synthetic' not in sys.argv:
        gc.collect()
        time.sleep(.05)
        cma = cma_used()
        for pair in [('yuv', 'nv21'), ('nv21', 'yuv')]:
            check_pair(*pair, 12)
        gc.collect()
        time.sleep(.1)
        print('PASS two ISP paths, direct color conversion, CMA change KiB', cma_used() - cma)
