# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise RGA transforms with generated color patterns and padded NV12/NV21."""
import gc
import signal
import sys
import time

import numpy as np
import visiong as vg

from bench_camera_isp import cma_used, rga_count


def timing(label, fn, n=20):
    for _ in range(3):
        fn()
    times = []
    irqs = rga_count()
    for _ in range(3):
        t = time.monotonic()
        for _ in range(n):
            fn()
        times.append((time.monotonic()-t)*1000/n)
    print("BENCH", label, "ms", round(sorted(times)[1], 3), "irqs_per", (rga_count()-irqs)/(3*n))


def speed():
    c = vg.Camera(640, 480)
    try:
        c.skip(24)
        frame = c.snapshot()
        cpu = vg.ImageBuffer.from_bytes(frame.data, 640, 480, "nv12")
        for label, src in [("dma", frame), ("cpu", cpu)]:
            timing(label+".flip_xy", lambda: src.flip(True, True))
            timing(label+".chain", lambda: src.crop(80, 60, 480, 360).resize(320, 240).to_format("bgr888"))
            if hasattr(src, "transform"):
                timing(label+".transform", lambda: src.transform(320, 240, "bgr888", (80,60,480,360)))
                timing(label+".fast", lambda: src.transform(320, 240, "bgr888", (80,60,480,360), fast=True))
                ref = src.crop(80,60,480,360).resize(320,240).to_format("bgr888")
                out = src.transform(320,240,"bgr888",(80,60,480,360))
                assert ref.data == out.data
                a = np.frombuffer(ref.data, dtype=np.uint8).astype(np.int16)
                b = np.frombuffer(out.data, dtype=np.uint8).astype(np.int16)
                print("TEST transform delta", label, float(abs(a-b).mean()), int(abs(a-b).max()))
    finally:
        c.release()


def check(w, h, fmt):
    y = np.arange(w*h, dtype=np.uint8).reshape(h, w)
    uv = np.arange(w*h//2, dtype=np.uint8).reshape(h//2, w//2, 2)
    data = y.tobytes()+uv.tobytes()
    frame = vg.ImageBuffer.from_bytes(data, w, h, fmt)
    crop = frame.crop(6, 4, 70, 52)
    expected = y[4:56, 6:76].tobytes()+uv[2:28, 3:38].tobytes()
    assert crop.data == expected, ("crop", fmt, w, h)
    prev = rga_count()
    both = frame.flip(True, True)
    assert rga_count() - prev == 1
    assert both.data == frame.rotate(180).data
    for x, z, step_x, step_y in [(True, False, -1, 1), (False, True, 1, -1), (True, True, -1, -1)]:
        flipped = frame.flip(x, z)
        assert flipped.data == y[::step_y, ::step_x].tobytes()+uv[::step_y, ::step_x].tobytes(), (fmt, x, z)
    assert frame.rotate(90).rotate(270).data == data
    assert crop.rotate(180).flip(True, True).data == expected
    assert frame.resize(w, h).data == data
    assert frame.to_grayscale().data == y.tobytes()
    assert frame.data == data
    assert frame.transform(52, 70, "auto", (6, 4, 70, 52), 90).data == crop.rotate(90).data
    assert frame.transform(70, 52, "bgr888", (6, 4, 70, 52)).data == crop.to_format("bgr888").data
    for roi in ((-2, 0, 10, 10), (1, 0, 10, 10), (0, 2, w, h)):
        try:
            frame.transform(80, 60, "auto", roi)
        except (RuntimeError, ValueError):
            continue
        raise AssertionError("Invalid crop accepted")
    print("PASS RGA", fmt, w, h, "crop, rotate, flip, identity resize, luma")


def contrast():
    row = b"".join(bytes([v])*40 for v in (16, 60, 128, 235, 128, 16, 235, 91))
    chroma = b"".join(bytes(pair)*20 for pair in ((128,128),(120,220),(64,32),(128,128),
                                                 (240,112),(128,128),(52,134),(128,128)))
    src = vg.ImageBuffer.from_bytes(row*240 + chroma*120, 320, 240, "nv12")
    ref = src.crop(40,30,240,180).resize(160,120).to_format("bgr888")
    n = rga_count()
    accurate = src.transform(160,120,"bgr888",(40,30,240,180))
    assert rga_count() == n + 2 and accurate.data == ref.data
    n = rga_count()
    fused = src.transform(160,120,"bgr888",(40,30,240,180),fast=True)
    assert rga_count() == n + 1
    a = np.frombuffer(ref.data, dtype=np.uint8).astype(np.int16)
    b = np.frombuffer(fused.data, dtype=np.uint8).astype(np.int16)
    print("TEST color bars mean,max", float(abs(a-b).mean()), int(abs(a-b).max()))
    assert float(abs(a-b).mean()) < 6
    big = vg.ImageBuffer.from_bytes(bytes([63])*480*320*3,480,320,"bgr888").rotate(180)
    patch = vg.ImageBuffer.from_bytes(bytes([10,30,70])*400*280,400,280,"bgr888")
    big.paste(patch,40,20)
    rows = np.frombuffer(big.data, dtype=np.uint8).reshape(320,480,3)
    assert rows[20:300,40:440].tobytes() == patch.data
    assert rows[:20].tobytes() == bytes([63])*480*20*3
    print("PASS large DMA paste and preserved border")


if __name__ == "__main__":
    signal.alarm(90)
    if "--speed" in sys.argv:
        speed()
    else:
        contrast()
        ramp = vg.ImageBuffer.from_bytes(bytes(range(256))*128, 256, 128, "gray8")
        for fmt in ("bgr888", "rgb888", "nv12", "nv21"):
            assert ramp.transform(256,128,fmt).data == ramp.to_format(fmt).data
            assert ramp.transform(128,64,fmt).data == ramp.resize(128,64).to_format(fmt).data
        print("PASS gray ramp has neutral chroma")
        for key in ("nv12", "nv21"):
            for dims in [(112,80), (98,72), (164,102)]:
                check(*dims, key)
        gc.collect()
        print("PASS chain release CMA KiB", cma_used())
    signal.alarm(0)
