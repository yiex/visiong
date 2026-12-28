# SPDX-License-Identifier: LGPL-3.0-or-later
"""OpenMV-style gray and HSV tracking, exact ROI and pitched inputs on RV1106."""
import gc
import os
import signal
import time

import numpy as np
import visiong as vg
from bench_camera_isp import cma_used, rga_count


def found(image, thresholds, **opts):
    return sorted((b.x, b.y, b.w, b.h, b.cx, b.cy, b.pixels, b.code)
                  for b in image.find_blobs(thresholds, merge=False, **opts))


def rect(x, y, w, h, code=1):
    return (x, y, w, h, x + (w-1)//2, y + (h-1)//2, (w-1)*(h-1), code)


def gray_tests(w, h):
    pixels = np.zeros((h, w), dtype=np.uint8)
    pixels[:12, :10] = 95
    pixels[h-14:, w-16:] = 110
    pixels[h//2-5:h//2+5, w//2-6:w//2+6] = 100
    cpu = vg.ImageBuffer.from_numpy(pixels)
    dma = cpu.to_dma()
    small = rect(w//2-6, h//2-5, 12, 10)
    expected = sorted([rect(0, 0, 10, 12), small, rect(w-16, h-14, 16, 14)])
    assert found(dma, [(95, 110)]) == expected
    assert found(dma, [(0, 94)], invert=True) == expected
    assert found(dma, [(-10, 255)]) == [rect(0, 0, w, h)]
    assert not found(dma, [(111, 256)])
    assert found(dma, [(100, 100)], roi=(w//2-8, h//2-6, 17, 13)) == [small]
    for image in (cpu, dma):
        for kernel in (0, 3, 5):
            opts = dict(erode_size=kernel, dilate_size=kernel)
            assert found(image, [(110, 95)], **opts) == expected
            assert found(image, [(94, 0)], invert=True, **opts) == expected
            assert found(image, [(100, 100)], **opts) == [small]
    # Dense and sparse maps, including collapse after erosion.
    y, x = np.arange(h, dtype=np.uint16)[:, None], np.arange(w, dtype=np.uint16)[None, :]
    sample = vg.ImageBuffer.from_numpy(((y * 3 + x * 2 + (x ^ y) % 7) & 255).astype(np.uint8))
    for e, d in [(0, 3), (3, 0), (3, 5), (5, 3), (5, 5)]:
        opts = dict(erode_size=e, dilate_size=d, pixels_threshold=0, area_threshold=0)
        for t in [(0, 10), (22, 135), (234, 255), (96, 96)]:
            a = found(sample, [t], **opts)
            b = found(sample.to_dma(), [t], **opts)
            assert a == b, (w, h, e, d, t, len(a), len(b), a[:2], b[:2])
    assert dma.data == pixels.tobytes()


def color_tests(w, h):
    data = np.zeros((h, w, 3), dtype=np.uint8)
    data[5:16, 7:18] = (253, 200, 255)
    data[5:16, 18:29] = (2, 200, 255)
    data[h-13:, w-21:] = (82, 255, 100)
    th = [(250, 4, 200, 255, 200, 255), (80, 85, 221, 255, 50, 120)]
    source = vg.ImageBuffer.from_numpy(data, 'hsv888')
    dma = source.to_dma()
    first, second = rect(7, 5, 22, 11), rect(w-21, h-13, 21, 13, 2)
    for image in (source, dma):
        for k in (0, 3, 5):
            opts = dict(erode_size=k, dilate_size=k)
            assert found(image, th, **opts) == [first, second]
            assert found(image, th, roi=(3, 3, 31, 19), **opts) == [first]
        assert found(image, th, roi=(9, 9, 19, 7)) == [rect(9, 9, 19, 7)]
        assert found(image, [(250, 4, 200, 255, 200, 255)], invert=True) == [rect(0, 0, w, h)]
        try:
            image.find_blobs(th, roi=(-1, 0, 6, 8))
        except ValueError:
            pass
        else:
            raise AssertionError('negative ROI accepted')
    assert dma.data == data.tobytes()


def main():
    irq = rga_count()
    engine = vg.IVE()
    for w, h in [(66, 70), (126, 74), (128, 76), (194, 122), (320, 240), (638, 478)]:
        gray_tests(w, h)
        color_tests(w, h)
        print('PASS gray, HSV', w, h, flush=True)
    assert rga_count() == irq
    print('DATA blob transfers', engine.stats())
    if os.getenv('VISIONG_IVE_DMA') != '0':
        assert engine.stats()['gray_inputs_dma'] > 120
    gc.collect()
    time.sleep(.1)
    before = cma_used()
    fds = len(os.listdir('/proc/self/fd'))
    for _ in range(3):
        color_tests(w, h)
    gc.collect()
    time.sleep(.1)
    assert cma_used() == before and len(os.listdir('/proc/self/fd')) == fds
    print('PASS stable blob CMA and FDs, no RGA')


if __name__ == '__main__':
    signal.alarm(60)
    main()
