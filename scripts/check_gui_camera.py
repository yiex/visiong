# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optional RV1106 camera/GUI lease test. No file, display or USB output."""
import gc
import signal
import time
import visiong as vg


def rss():
    with open("/proc/self/status") as f:
        return int(f.read().split("VmRSS:")[1].split()[0])


def test():
    ui = vg.GUI(320, 240)
    panel = vg.GUI(640, 360)
    times = []
    # Force same-source and target, then confirm retained views and format.
    frame = vg.ImageBuffer.create(320, 240, "bgr", (87, 30, 200))
    previous = frame.data
    original = frame.numpy_view()
    with ui.frame(frame):
        ui.image(frame, rect=(8, 8, 128, 96))
    assert original.tobytes() == previous
    assert frame.data != previous and frame.data[(320*30+20)*3:][:3] == previous[:3]
    del original, frame
    print("PASS aliasing image, destination detached and source retained", flush=True)

    with vg.Camera(640, 360, format="bgr") as cam:
        for i in range(270):
            frame = cam.snapshot_latest()
            assert frame.is_valid()
            if i == 30:
                gc.collect()
                before = rss()
            if i % 30 == 1:
                try:
                    with ui.frame():
                        ui.image(frame)
                        raise ArithmeticError("cancel this camera frame")
                except ArithmeticError:
                    pass
            pressed = (120, 85) if i % 2 == 0 else []
            t = time.monotonic_ns()
            with ui.frame(touch=pressed, dt=.02):
                hit = ui.image(frame, select="point", rect=(0, 0, 320, 180))
                ui.range_slider("亮度", 0, 255, default=(30, 170), rect=(0, 181, 320, 59))
            if i >= 30:
                times.append((time.monotonic_ns()-t)/1e6)
            if i % 30 == 1:
                assert hit is None, "cancelled tap leaked into the next frame"
            elif i % 2:
                assert hit == (241, 171), (i, hit)
                if i % 30 == 5:
                    offset = (85*320+120)*3
                    src = (171*640+241)*3
                    assert ui._blank.data[offset:offset+3] == frame.data[src:src+3]
            with panel.frame(frame, touch=(), overlay=True, dt=.02):
                assert panel.roi() is None
                panel.badge("Live", icon="dot", rect=(10, 10, 80, 30))
            del frame
    gc.collect()
    times.sort()
    print("BENCH 640x360 packed live to 320x180 + range slider p50/p95 ms",
          round(times[len(times)//2], 3), round(times[int(len(times)*.95)], 3))
    print("BENCH camera released RSS delta KiB", rss() - before)
    print("PASS camera frame leases, cancel, point mapping and reuse", len(times))


if __name__ == "__main__":
    signal.alarm(60)
    test()
