# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run from the USB script launcher. Control the preview with q=75 or ping.
The program exits on its own and leaves no files.
"""
import json
import os
import signal
import time
import visiong as vg
import _visiong


def run():
    width, height = map(int, os.environ.get("VG_PREVIEW_SIZE", "640x480").split("x"))
    count = int(os.environ.get("VG_PREVIEW_N", "240"))
    mode = os.environ.get("VG_PREVIEW_MODE", "sync")
    camera = vg.Camera(width, height, os.environ.get("VG_PREVIEW_FMT", "yuv"))
    display = vg.DisplayUSB(75)
    asynchronous = mode == "latest"
    submit = display.submit if asynchronous else display.display
    take = getattr(camera, "snapshot_latest", camera.snapshot)
    print("TEST preview", os.path.dirname(_visiong.__file__), mode, width, height, flush=True)
    try:
        camera.skip(12)
        n = 0
        start_cpu = time.process_time()
        start = time.monotonic()
        for _ in range(count):
            cmd = vg.read_command()
            if cmd == "ping":
                print("TEST pong", n, flush=True)
            if cmd and cmd.startswith("q=") and cmd[2:].isdigit():
                display.quality = int(cmd[2:])
                print("TEST quality", display.quality, flush=True)
            img = take()
            assert submit(img), "preview rejected"
            del img
            n += 1
        if asynchronous:
            assert display.flush()
        duration = time.monotonic() - start
        cpu = time.process_time() - start_cpu
        result = dict(mode=mode, frames=n, fps=round(n/duration, 3), cpu_ms=round(cpu*1000/n, 3))
        if hasattr(camera, "capture_info"):
            caps = camera.capture_info()
            result.update({k: caps[k] for k in ("cpu_copies", "dma_exports", "dma_imports", "requeue_errors", "damaged")})
        if hasattr(display, "stats"):
            result.update(display.stats())
        print("RESULT", json.dumps(result), flush=True)
    finally:
        display.close()
        camera.release()


if __name__ == "__main__":
    signal.alarm(50)
    run()
    signal.alarm(0)
