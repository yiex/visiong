# SPDX-License-Identifier: LGPL-3.0-or-later
"""Measure repeated transfers from a fixed frame, without storing image data."""
import time
import visiong as vg

from bench_camera_isp import rga_count


def measure(what, fn, n):
    for _ in range(5):
        fn()
    times = []
    irqs = rga_count()
    for _ in range(5):
        start = time.monotonic()
        for _ in range(n):
            fn()
        times.append(1e6 * (time.monotonic() - start) / n)
    print("BENCH", what, "us_median", round(sorted(times)[2], 2), "RGA", rga_count() - irqs)


def bench(fmt):
    cam = vg.Camera(640, 480, fmt)
    try:
        cam.skip(24)
        frame = cam.snapshot()
        measure(fmt + ".data", lambda: frame.data, 24)
        if fmt == "yuv":
            measure("yuv.to_grayscale", frame.to_grayscale, 10)
            measure("yuv.numpy_view", frame.numpy_view, 100)
            if hasattr(frame, "yuv_planes"):
                measure("yuv.luma_view", frame.luma_view, 100)
                measure("yuv.yuv_planes", frame.yuv_planes, 100)
                measure("yuv.luma_mean", lambda: frame.luma_view()[::16, ::16].mean(), 60)
        del frame
    finally:
        cam.release()


if __name__ == "__main__":
    for token in ("yuv", "gray", "bgr"):
        bench(token)
