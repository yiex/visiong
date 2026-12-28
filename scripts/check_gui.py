# SPDX-License-Identifier: LGPL-3.0-or-later
"""Headless touch replay, pixel checks and lifecycle recovery on VisionG ARM."""
import gc
import math
import os
import signal
import socket
import time

import visiong as vg


def reject(fn, errors=(ValueError, RuntimeError, TypeError)):
    try:
        fn()
    except errors:
        return
    raise AssertionError(f"Unexpected success: {fn}")


def gestures():
    img = vg.ImageBuffer.create(320, 240, "bgr")
    g = vg.GUI()
    callbacks = []

    def frame(pt=(), dt=.016, page="test"):
        with g.frame(img, pt, title="Touch", page=page, back=True, action="Reset", dt=dt):
            idx = g.tabs(["A", "B", "C"])
            val = g.switch("State", on_change=callbacks.append)
            num = g.slider("Speed", default=50)
            g.row(2)
            left = g.button("Left")
            hold = g.long_pressed
            right = g.button("Right", enabled=False)
            return idx, val, num, left, hold, right, g.back, g.action, g.swipe

    assert frame()[:3] == (0, False, 50)
    assert not frame((45, 210))[3]
    assert not frame((48, 211))[3]
    assert frame()[3]
    assert not frame()[3]
    frame((30, 213))
    frame((233, 214))
    result = frame()
    assert not any(result[3:8]) and result[8] == "right"
    frame((278, 207))
    assert not frame()[5]
    frame((60, 210))
    assert frame((60, 210), .55)[4]
    assert not frame((60, 210), .12)[4] and not frame()[3]
    for bad in ([(40, 210), (260, 90)], [(-1, 219)], [(324, 219)]):
        frame((45, 213))
        frame(bad)
        frame((45, 213))
        assert not frame()[3]
    frame((65, 208))
    assert not frame(page="other")[3]
    frame((288, 19))
    assert frame()[7] and not frame()[7]
    frame((12, 18))
    assert frame()[6]
    frame((221, 68))
    assert frame()[0] == 2
    frame((55, 110))
    assert frame()[1] and frame()[1] and callbacks == [True]
    frame((160, 161))
    assert frame((200, 159))[2] > 50
    n = frame()
    assert n[8] == "" and 50 < n[2] <= 100
    frame((201, 160))
    frame((199, 89))
    assert frame()[2] == n[2]
    frame((111, 160))
    assert frame()[2] <= 5
    g.reset()
    assert frame()[:3] == (0, False, 50)
    with g.frame(img, []):
        g.row(3)
        for col in range(3):
            g.button(str(col))
        g.label("中文 / English", "center")
        g.progress(30)
        g.switch("Touch", default=True)
        g.set_theme("light")
        g.toast("Ready", .05)
    print("PASS tap, cancellation, hold, swipe, navigation, value callbacks")


def scrolling():
    g, img = vg.GUI(), vg.ImageBuffer.create(320, 240, "bgr")
    values = []
    def frame(point=(), dt=1/60):
        with g.frame(img, point, title="Params", action="OK", dt=dt):
            assert not g.action
            g.slider("Camera", default=50, on_change=values.append)
            for n in range(10):
                assert not g.button(str(n))
            return g.scroll_y

    assert frame() == 0
    frame((220, 75))
    a = frame((222, 45))
    b = frame((222, 18))
    assert a == 30 and b == 57 and not values
    frame()
    c = frame()
    assert c > b
    assert frame((300, 18)) == c
    assert frame() == c
    frame((182, 165))
    frame((179, 125))
    for _ in range(5):
        frame((179, 125))
    d = frame()
    assert frame() == d
    for _ in range(5):
        frame((101, 205))
        frame((107, 55))
        frame()
    assert math.isclose(frame(), 336, abs_tol=1)
    print("PASS directional lock, drag, brake, rest, fling, bounds")


def pixels():
    def sample(data, x, y, ch):
        off = (y*96+x)*ch
        return tuple(data[off:off+ch])

    # Primary is opaque, the glass style blends on top of the preview.
    for fmt, solid, mixed in (("bgr", (196, 231, 91), (28, 17, 10)),
                              ("rgb", (91, 231, 196), (10, 17, 28)),
                              ("rgba8888", (91, 231, 196, 255), (12, 21, 35, 202))):
        n = len(solid)
        canvas = vg.ImageBuffer.from_bytes(bytes(96*80*n), 96, 80, fmt)
        g = vg.GUI(96, 80)
        with g.frame(canvas, [], overlay=True):
            g.button("", key="glass", rect=(-10, -10, 60, 46))
            g.button("", key="solid", rect=(10, 42, 44, 30), primary=True)
            g.button("", key="edge", rect=(79, 38, 44, 48), primary=True)
        data = canvas.data
        for x,y in [(10, 42), (55, 55), (20, 75), (93, 10), (80, 39)]:
            assert sample(data,x,y,n) == (0,)*n, (fmt,x,y,sample(data,x,y,n))
        for x,y in [(14, 57), (51, 56), (95, 79)]:
            assert sample(data,x,y,n) == solid, (fmt,x,y,sample(data,x,y,n))
        for x, y in [(0, 10), (22, 0), (25, 25)]:
            assert sample(data,x,y,n) == mixed, (fmt,x,y,sample(data,x,y,n))
        assert any(sample(data,x,y,n) not in (solid, (0,)*n)
                   for x in range(10,21) for y in range(42,53))
    # The command list can move while appending user strings.
    g = vg.GUI()
    canvas = vg.ImageBuffer.create(320, 240, "bgr")
    for iteration in range(3):
        with g.frame(canvas, []):
            for i in range(128):
                g.label(str(i)+" 世界", rect=(i%8*40, (i//8)*15, 40, 16))
            gc.collect()
        if not iteration:
            expected = canvas.data
        assert canvas.data == expected
    # CPU-backed vectors and borrowed NumPy owners are pinned differently
    # from DMA storage. Drawing must not change a view the user still holds.
    import numpy as np
    for copy in (False, True):
        source = np.zeros((240, 320, 3), dtype=np.uint8)
        img = vg.ImageBuffer.from_numpy(source, "bgr", copy=copy)
        old = img.numpy_view()
        with g.frame(img, [], overlay=True):
            g.button("OK", primary=True)
        assert old.max() == 0 and source.max() == 0 and img.numpy_view().max() > 100
    print("PASS scissor, rounded fill, stroke, alpha, RGB/BGR/RGBA, queue growth and pins")


def invalid_calls():
    img = vg.ImageBuffer.create(320, 240, "bgr")
    g = vg.GUI()
    reject(lambda: vg.GUI(-1, 240))
    assert not hasattr(vg, "Canvas") and not hasattr(vg._mod, "GUI")
    for name in ("begin_window", "begin_frame", "end_frame", "get_canvas",
                 "layout_row_dynamic", "push_style_vec2", "combo_begin", "chart_begin"):
        assert not hasattr(g, name), name
    # checkbox is now a first-class TouchGUI row with page state. The
    # retired window/canvas entry points above must still be absent.
    with g.frame(img, []):
        assert g.checkbox("Test", default=True) is True
    for orphan in (lambda: g.label("orphan"), lambda: g.row(1), lambda: g.switch("test"),
                   lambda: g.checkbox("orphan"), lambda: g.point(), lambda: g.roi(),
                   lambda: g.button("test"), lambda: g.slider("test"), lambda: g.progress(30)):
        reject(orphan)
    def draw(fn, **opts):
        with g.frame(img, [], **opts):
            fn()
    reject(lambda: draw(lambda: None, dt=math.nan))
    reject(lambda: draw(lambda: draw(lambda: None)))
    reject(lambda: draw(lambda: g.row(0)))
    reject(lambda: draw(lambda: g.button("x", rect=(0,0,-1,33))))
    reject(lambda: draw(lambda: g.slider("Gain", 3, 5, 1, 2)))
    reject(lambda: draw(lambda: g.slider("Gain", 3, 0, 5, 0)))
    reject(lambda: draw(lambda: g.progress(-1, 0)))
    reject(lambda: draw(lambda: g.tabs([], 0)))
    reject(lambda: draw(lambda: g.progress(30, math.inf)))
    reject(lambda: draw(lambda: g.button("x", style="unknown")))
    reject(lambda: draw(lambda: g.label("x", "where")))
    for i in range(8):
        try:
            with g.frame(img, (50, 20)):
                g.button("Test")
                raise LookupError("User script stopped")
        except LookupError:
            pass
        with g.frame(img, []):
            assert not g.button("Test")
    def duplicate():
        with g.frame(img, []):
            g.switch("Check")
            g.switch("Check")
    reject(duplicate)
    with g.frame(img, []):
        g.switch("Check")
        g.switch("Check", key="2")
    reject(lambda: g.row(2))
    print("PASS invalid calls and recovery")


def editor():
    ui = vg.GUI()
    calls = []
    hits = []

    def frame(point=(), dt=.016, page="config", show=True):
        with ui.frame(touch=point, dt=dt, page=page, title="识别设置", back=True, action="Exit"):
            if ui.action or ui.back or ui.swipe:
                hits.append("nav")
            if not show:
                return
            name = ui.input("相册", default="风景", max_length=4, on_change=calls.append)
            n = ui.number("阈值", default=.35, min=0, max=1, decimals=2, on_change=calls.append)
            m = ui.number("偏移", min=-50, max=99, default=0, on_change=calls.append)
            if ui.button("Apply"):
                hits.append("button")
            return name, n, m

    def tap(x, y):
        frame((x, y))
        frame()
        return frame()

    assert frame() == ("风景", .35, 0)
    tap(95, 66)
    tap(206, 28)  # shift
    tap(22, 80)   # A
    tap(205, 28)
    tap(68, 80)   # b
    tap(295, 214) # digits
    tap(70, 80)
    tap(22, 80)
    tap(22, 80)  # beyond limit
    assert tap(297, 24)[0] == "Ab21"
    assert calls == ["Ab21"]
    tap(90, 68)
    tap(22, 80)
    assert tap(20, 20)[0] == "Ab21"  # cancel
    tap(50, 110)
    tap(160, 76)  # out of range
    assert tap(295, 25)[1] == .35
    tap(250, 24)  # erase
    tap(266, 215) # .
    tap(160, 124) # 5
    tap(160, 124) # 5
    tap(160, 124) # 5 past precision
    assert tap(290, 18)[1] == .55
    tap(50, 160)
    tap(55, 211)  # -
    tap(157, 82)  # 2
    assert tap(290, 18)[2] == -2
    assert calls == ["Ab21", .55, -2] and not hits
    tap(90, 68)
    frame((22, 80))
    frame(((22, 80), (200, 80)))
    frame()
    assert tap(290, 18)[0] == "Ab21"
    tap(90, 68)
    tap(22, 80)
    tap(68, 80)
    frame((250, 22))
    for _ in range(8):
        frame((250, 22), .12)
    frame()
    assert tap(290, 18)[0] == ""
    assert calls[-1] == "" and not hits

    tap(90, 68)
    tap(22, 80)
    frame(show=False)
    assert frame()[0] == ""
    tap(90, 68)
    tap(22, 80)
    assert frame(page="other")[0] == "风景"
    assert frame()[0] == ""
    with ui.frame(page="config"):
        ui.reset()
    assert frame() == ("风景", .35, 0)
    for bad in (lambda: ui.number("n", min=2, max=1),
                lambda: ui.number("n", decimals=-1),
                lambda: ui.number("n", default=math.nan),
                lambda: ui.input("n", default="abc", max_length=2)):
        with ui.frame():
            reject(bad)
    print("PASS touch keyboard, precision, confirm, cancel, navigation and isolation")


def remote():
    listener = vg.Touch("fake", "bind=127.0.0.1,port=35876")
    try:
        g = vg.GUI(touch=listener)
        s = socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        def send(what,x=55,y=20):
            s.sendto(f"faketouch,{what},{x},{y},320,240\n".encode(), ("127.0.0.1",35876))
        def frame():
            with g.frame():
                return g.button("Press")
        send("down")
        send("up")
        assert not frame() and frame() and not frame()
        send("down")
        send("cancel")
        assert not frame() and not frame() and not frame()
        send("down")
        send("up")
        assert not frame() and frame()
        send("down")
        send("move",225,20)
        send("up",225,20)
        assert not frame() and not frame() and not frame()
        send("down")
        send("up", 270, 20)
        assert not frame() and not frame() and not frame()
        send("move")
        send("up")
        assert not frame() and not frame()
        send("down")
        assert not frame()
        listener.release()
        assert not listener.is_pressed() and not frame()
        s.close()
    finally:
        listener.release()
    print("PASS simulated touch queue and cancellation")


def stress():
    def rss():
        with open("/proc/self/status") as f:
            return next(int(s.split()[1]) for s in f if s.startswith("VmRSS:"))
    img = vg.ImageBuffer.create(320,240,"bgr")
    def menu(ui, n):
        with ui.frame(img, [], title="相机设置", back=True):
            ui.tabs(["照片","录像","定时"])
            ui.switch("水平镜像")
            ui.slider("亮度", value=n % 255, max=255)
            ui.row(2)
            ui.button("Gallery", icon="gallery")
            ui.button("拍照", icon="camera",primary=True)
    g = vg.GUI()
    for i in range(25):
        menu(g,i)
    gc.collect()
    before = rss()
    times = []
    for i in range(320):
        t = time.monotonic_ns()
        menu(g,i)
        times.append((time.monotonic_ns()-t)/1e6)
    for i in range(80):
        menu(vg.GUI(),i)
    gc.collect()
    growth = rss()-before
    print("BENCH menu320 ms p50/p95", *(round(sorted(times)[i],3) for i in (160,304)),
          "rss delta KiB", growth, flush=True)
    assert growth < 3072
    print("PASS GUI stress")


if __name__ == "__main__":
    signal.alarm(45)
    for case in (gestures, scrolling, pixels, invalid_calls, editor, remote, stress):
        print("TEST", case.__name__, flush=True)
        case()
    print("PASS touch GUI")
