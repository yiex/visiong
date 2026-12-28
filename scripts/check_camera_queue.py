# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise DMA frame ownership and backpressure on a real VisionG camera."""
import gc
import os
import signal
import sys
import threading
import time

import visiong as vg

from bench_camera_isp import cma_used, rga_count


def fd_count():
    return len(os.listdir("/proc/self/fd"))


def capture(fmt, dma):
    c = vg.Camera(320, 240, fmt)
    hold = []
    try:
        rga = rga_count()
        c.skip(12)
        assert rga == rga_count(), "warmup ran RGA"
        before = c.capture_info()
        assert before["skipped"] == 12 and not before["cpu_copies"], before
        assert before["dma_exports"] + before["dma_imports"] == (before["buffers"] if dma else 0), before
        for _ in range(18):
            assert c.snapshot().is_valid()
        steady = fd_count()
        start = c.capture_info()
        time.sleep(0.14)
        latest = c.snapshot_latest()
        stats = c.capture_info()
        assert latest.is_valid() and stats["sequence"] > start["sequence"] + 1, stats
        assert stats["skipped"] > start["skipped"], stats
        del latest
        for _ in range(32):
            assert c.snapshot().is_valid()
        assert fd_count() == steady, (steady, fd_count())
        stats = c.capture_info()
        assert stats["dma_exports"] == before["dma_exports"] and not stats["requeue_errors"], stats
        assert stats["dma_imports"] == before["dma_imports"] and not stats["damaged"], stats
        assert stats["cpu_copies"] == (0 if dma else 51), stats
        # Retain more RGB frames than the conversion pool can serve.
        raw_dma = dma and fmt in ("gray", "yuv") and stats["crop_backend"] != "post"
        count = stats["buffers"] + 3 if raw_dma else 5
        for _ in range(count):
            image = c.snapshot()
            token = dict(yuv="YUV420SP", gray="GRAY8", bgr="BGR888", rgb="RGB888")[fmt]
            assert image.is_valid() and image.format == token, repr(image)
            hold.append((image, image.data))
        if raw_dma:
            assert c.capture_info()["pressure_copies"] == count - stats["buffers"] + 1
        print("TEST retained", fmt, "dma", dma, count, "exports", stats["dma_exports"],
              "imports", stats["dma_imports"], "copies", stats["cpu_copies"], "skipped", stats["skipped"], "fd", steady)
    finally:
        c.release()
    del c, image
    gc.collect()
    assert all(frame.data == original for frame, original in hold)
    other = vg.Camera(320, 240, fmt)
    try:
        for _ in range(10):
            assert other.snapshot().is_valid()
        assert all(frame.data == original for frame, original in hold)
        hold.clear()
        gc.collect()
        assert other.snapshot().is_valid() and not other.capture_info()["requeue_errors"]
    finally:
        other.release()
    print("PASS retained content after close / reopen", fmt)


def race():
    camera = vg.Camera(320, 240)
    seen = []
    def reader():
        for _ in range(40):
            frame = camera.snapshot()
            if not frame.is_valid():
                break
            seen.append((camera.capture_info()["sequence"], frame.data[:16]))
    worker = threading.Thread(target=reader)
    worker.start()
    time.sleep(0.16)
    camera.release()
    worker.join()
    assert seen and all(len(sample) == 16 for _, sample in seen)
    print("PASS concurrent snapshot / release", len(seen))


if __name__ == "__main__":
    signal.alarm(65)
    dma = os.getenv("VISIONG_CAMERA_DMA") != "0"
    for fmt in sys.argv[1:] or ["yuv", "gray", "bgr"]:
        capture(fmt, dma)
    race()
    gc.collect()
    print("PASS queue", "dma", dma, "fd", fd_count(), "CMA KiB", cma_used())
    signal.alarm(0)
