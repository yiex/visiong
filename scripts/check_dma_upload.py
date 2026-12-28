# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check MMZ ownership, row padding and reuse on RV1106."""
import gc
import os
import signal
import time
import numpy as np
import visiong as vg
from bench_camera_isp import cma_used


def check():
    for width, height in [(66, 50), (320, 240), (638, 478)]:
        for name, bpp in [('gray8', 8), ('bgr888', 24), ('rgb888', 24),
                          ('rgba8888', 32), ('nv12', 12), ('nv21', 12)]:
            pixels = np.arange(width * height * bpp // 8, dtype=np.uint8).tobytes()
            image = vg.ImageBuffer.from_bytes(pixels, width, height, name)
            assert not image.is_dma
            out = image.to_dma()
            assert out.is_dma and out.data == pixels
            active = len(os.listdir('/proc/self/fd'))
            alias = out.to_dma()
            assert alias.is_dma and active == len(os.listdir('/proc/self/fd'))
            del out, image
            assert alias.data == pixels and alias.copy().data == pixels
            del alias
    # A mutable external buffer is snapshotted, not aliased.
    pixels = np.arange(66 * 50, dtype=np.uint8).reshape(50, 66)
    external = vg.ImageBuffer.from_numpy_zero_copy(pixels)
    assert not external.is_dma
    expected = pixels.tobytes()
    img = external.to_dma()
    view = img.luma_view()
    pixels[:] = 0
    del img, pixels, external
    gc.collect()
    assert view.tobytes() == expected
    del view


def main():
    check()
    gc.collect()
    time.sleep(.1)  # dma-heap releases buffers on a deferred-free worker
    cma, fds = cma_used(), len(os.listdir('/proc/self/fd'))
    for _ in range(5):
        check()
    time.sleep(.1)
    assert cma_used() == cma and len(os.listdir('/proc/self/fd')) == fds, (cma, cma_used(), fds)
    camera = vg.Camera(640, 480)
    try:
        camera.skip(12)
        frame = camera.snapshot()
        dma = frame.to_dma()
        ref = frame.data
        del frame
        camera.skip(20)
    finally:
        camera.release()
    assert dma.is_dma and dma.data == ref
    print("PASS to_dma exact bytes x 108, read-only views, external copies, camera lifetime, CMA and fds")


if __name__ == "__main__":
    signal.alarm(40)
    main()
