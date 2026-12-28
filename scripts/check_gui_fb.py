# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit ST7789V 320x240 RGB565 test. Temporarily replaces the visible frame."""
import gc
import signal
import socket
import time

import numpy as np

import visiong as vg


def irq():
    with open("/proc/interrupts") as f:
        return next(int(line.split()[1]) for line in f if line.rstrip().endswith("rga2"))


def check_pixels(read):
    display = vg.DisplayFB()
    try:
        assert (display.screen_width, display.screen_height) == (320, 240)
        for rgb, pixel in (((255, 0, 0), b"\x00\xf8"), ((0, 255, 0), b"\xe0\x07"),
                           ((0, 0, 255), b"\x1f\x00")):
            image = vg.ImageBuffer.create(320, 240, "bgr", rgb)
            assert display.display(image) and display.flush()
            assert read() == pixel * (320*240), rgb
        start, before = time.monotonic(), irq()
        for _ in range(60):
            assert display.display(image) and display.flush()
        delta = irq()-before
        print("BENCH framebuffer render ms", round((time.monotonic()-start)*1000/60, 3),
              "RGA interrupts", delta)
        assert delta == 60
        # A borrowed NumPy array cannot be freed or mutated by a native worker.
        a = np.zeros((240,320,3), dtype=np.uint8)
        a[:, :, 1] = 255
        assert display.display(vg.ImageBuffer.from_numpy_zero_copy(a, "bgr"))
        a[:] = 0
        assert display.flush() and read() == b"\xe0\x07" * (320*240)
        assert display.display(image, (0, 0, 320, 180))
        assert display.flush()
        assert read() == bytes(320*30*2) + pixel * (320*180) + bytes(320*30*2)
        assert display.display(image)
    finally:
        display.release()
    assert read() == pixel * (320*240)
    assert not display.display(image)
    assert not display.is_initialized()
    print("PASS RGB565, ROI, one RGA op, foreign buffer and final frame")


def check_touch(read):
    t = vg.Touch("fake", "bind=127.0.0.1,port=35877")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        with vg.GUI.screen(640, 360, preview=False, touch=t, fps=0) as ui:
            def frame():
                with ui.frame():
                    return (ui.button("Top", rect=(0, 0, 640, 45)),
                            ui.button("Middle", rect=(280, 140, 80, 80)))
            def tap(x, y):
                for action in ("down", "up"):
                    payload = f"faketouch,{action},{x},{y},320,240\n".encode()
                    sock.sendto(payload, ("127.0.0.1", 35877))
                assert frame() == (False, False)
                return frame()
            assert tap(160, 120) == (False, True)
            assert tap(160, 12) == (False, False)  # letterbox
            assert tap(160, 40) == (True, False)
        for mode in ("high", "low"):
            for _ in range(8):
                d = vg.DisplayFB(mode)
                assert d.display(vg.ImageBuffer.from_numpy_zero_copy(
                    np.zeros((240,320,3), dtype=np.uint8), "bgr"))
                del d
            gc.collect()
            assert not vg.DisplayFB.is_any_active()
    finally:
        t.release()
        sock.close()
    screens = []
    for theme in ("dark", "light"):
        with vg.GUI.screen(preview=False, touch=False, theme=theme) as ui:
            with ui.frame(title="显示测试"):
                ui.input("相册名称", default="Photo")
                ui.slider("亮度", default=50)
                ui.button("完成", primary=True)
        screens.append(read())
    assert screens[0] != screens[1] and all(len(set(v)) > 32 for v in screens)
    print("PASS projected touches, letterbox exclusion, shutdown and themes")


def main():
    signal.alarm(30)
    if vg.DisplayFB.is_any_active():
        raise RuntimeError("A framebuffer renderer is already active")
    with open("/sys/class/graphics/fb0/bits_per_pixel") as f:
        assert f.read().strip() == "16"
    with open("/sys/class/graphics/fb0/virtual_size") as f:
        assert f.read().strip() == "320,240"
    with open("/dev/fb0", "r+b", buffering=0) as f:
        def read():
            f.seek(0)
            return f.read(320*240*2)
        original = read()
        assert len(original) == 320*240*2
        try:
            check_pixels(read)
            check_touch(read)
        finally:
            f.seek(0)
            assert f.write(original) == len(original)
            assert read() == original
            print("PASS restored original framebuffer")


if __name__ == "__main__":
    main()
