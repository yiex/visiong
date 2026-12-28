# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare RKNN input bytes with the original conversion order on a 640 COCO model."""
import mmap
import os
import signal
import sys
import time
import zlib

import visiong as vg
from bench_camera_isp import rga_count
from bench_ive_color import pattern


def check(npu, view, image, order, keep, color, n):
    # Force separate conversion and resize as the reference.
    rgb = image.to_format(order)
    npu.set_input_image(0, rgb, color_order=order, keep_aspect=keep, pad_value=color)
    reference = view[:]
    del rgb
    # Poison the target before every new geometry to detect stale padding.
    npu.set_input_bytes(0, b'\xab' * len(reference))
    before = rga_count()
    start = time.monotonic()
    for _ in range(n):
        npu.set_input_image(0, image, color_order=order, keep_aspect=keep, pad_value=color)
    us = round((time.monotonic()-start) * 1e6 / n)
    ops = (rga_count() - before) / n
    assert view[:] == reference, (image.width, image.height, image.format, order, keep, color)
    exact = image.width == image.height == 640
    pad = keep and image.width != image.height
    scaled = (max(image.width, image.height) != 640) if keep else not exact
    assert ops == 1 + int(pad) + int(scaled), (image.format, image.width, image.height, keep, ops)
    irq = rga_count()
    npu.set_input_image(0, image, color_order=order, keep_aspect=keep, pad_value=color, fast=True)
    assert (rga_count() - irq) == (1 + int(pad))
    if not scaled:
        assert view[:] == reference
    if pad:
        assert view[0:3] == bytes([color]) * 3 and view[-3:] == bytes([color]) * 3
    if order == 'rgb' and image.format == 'YUV420SP':
        print('DATA tensor', image.width, image.height, keep, 'us', us,
              'irq', ops, 'crc', hex(zlib.crc32(reference)), 'fast crc', hex(zlib.crc32(view)))


def run():
    n = int(os.getenv('VG_TENSOR_N', '10'))
    npu = vg.LowLevelNPU(sys.argv[1])
    info = npu.input_tensor(0)
    assert info.size_bytes == info.size_with_stride_bytes == 640 * 640 * 3
    with mmap.mmap(npu.input_dma_fd(0), info.size_bytes,
                   flags=mmap.MAP_SHARED, prot=mmap.PROT_READ) as view:
        cases = 0
        for w, h in ((640, 640), (640, 480), (640, 360), (480, 640), (320, 240), (1280, 720)):
            for img in pattern(w, h):
                frame = img.to_dma()
                frame.set_yuv_range('full')
                for order in ('rgb', 'bgr'):
                    for keep in (True, False):
                        check(npu, view, frame, order, keep, 114 if order == 'rgb' else 59, n)
                        cases += 1
                del frame
    print('PASS', cases, 'direct RKNN input cases, full-range CSC, byte equality and padding')


if __name__ == '__main__':
    signal.alarm(80)
    run()
    signal.alarm(0)
