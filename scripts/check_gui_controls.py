# SPDX-License-Identifier: LGPL-3.0-or-later
"""Offline GUI interaction, buffer lifetime and rendering regression probes."""
from collections import deque
import gc
import os
import signal
import tempfile
import time

import visiong as vg


def reject(fn):
    try:
        fn()
    except (ValueError, TypeError, RuntimeError, IndexError, OverflowError):
        return
    raise AssertionError("unexpected success")


def test_form():
    ui = vg.GUI()
    checks, selected, expanded = [], [], []
    def draw(pt=(), name="settings"):
        with ui.frame(touch=pt, page=name, dt=.02):
            flag = ui.checkbox("HDR", on_change=checks.append, rect=(5, 5, 300, 42))
            mode = ui.radio(("Auto", "Low", "High"), on_change=selected.append, rect=(5, 50, 300, 120))
            more = ui.collapse("Advanced", on_change=expanded.append, rect=(5, 174, 300, 40))
            if more:
                ui.text("Calibration", rect=(5, 215, 300, 24))
            return flag, mode, more
    assert draw() == (False, 0, False)
    draw((235, 22))
    assert draw() == (True, 0, False)
    draw((87, 119))
    assert draw() == (True, 1, False)
    draw((105, 137))
    draw((105, 98))
    assert draw() == (True, 1, False)
    draw((101, 129))
    draw((101, 131))
    assert draw() == (True, 1, False)
    draw((101, 194))
    assert draw() == (True, 1, True)
    assert checks == [True] and selected == [1] and expanded == [True]
    assert draw(name="other") == (False, 0, False)
    assert draw() == (True, 1, True)
    ui.reset()
    assert draw() == (False, 0, False)
    def invalid():
        with ui.frame():
            ui.checkbox("X")
            ui.checkbox("X")
    reject(invalid)
    with ui.frame():
        assert ui.checkbox("X", key="x1", default=True)
        assert not ui.checkbox("X", key="x2")
    print("PASS checkboxes, radio rows, fold state, callbacks, key and page isolation")


def test_motion():
    ui = vg.GUI()
    changed, directions = [], []
    def draw(pt=()):
        with ui.frame(touch=pt, dt=.02):
            step = ui.wheel(range(10), default=4, rect=(0, 20, 140, 120), on_change=changed.append)
            pad = ui.dpad(rect=(150, 0, 165, 165), on_change=directions.append)
            ui.list(range(200))
            assert not ui.swipe and not ui.scroll_y, (ui.swipe, ui.scroll_y)
            return step, pad
    assert draw() == (4, (0, 0))
    draw((70, 132))
    assert draw()[0] == 5
    draw((70, 33))
    assert draw()[0] == 4
    draw((40, 123))
    assert draw((40, 42))[0] == 6
    assert draw((40, 0))[0] == 7
    assert draw()[0] == 7
    draw((70, 24))
    assert draw((103, 221))[0] == 2
    assert draw()[0] == 2
    assert changed == [5, 4, 6, 7, 2], changed
    points = [(232, 27), (287, 82), (232, 137), (177, 82), (232, 82)]
    expected = [(0, 1), (1, 0), (0, -1), (-1, 0), (0, 0)]
    assert [draw(p)[1] for p in points] == expected
    assert draw()[1] == (0, 0) and directions == expected
    assert draw(points[0])[1] == (0, 1)
    assert draw((142, 22))[1] == (0, 0)
    assert draw(points[:2])[1] == (0, 0)
    assert draw(points[1])[1] == (0, 0)
    assert draw()[1] == (0, 0)
    assert draw(points[1])[1] == (1, 0)
    assert draw()[1] == (0, 0)
    print("PASS wheel snapping, pad axes, safe release, multi-contact and parent scroll isolation")


class Lazy:
    def __init__(self, get, n=100000):
        self.calls, self.get, self.n = [], get, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        assert 0 <= i < self.n
        self.calls.append(i)
        return self.get(i)


def test_gallery():
    ui = vg.GUI()
    events = []
    image = vg.ImageBuffer.from_bytes(b"\x24\x31\xbb"*128, 16, 8, "bgr")
    pictures = Lazy(lambda i: image)
    def gallery(pt=(), **kw):
        pictures.calls.clear()
        with ui.frame(touch=pt, dt=.02):
            return ui.gallery(pictures, on_select=events.append, **kw)
    assert gallery() is None and pictures.calls == list(range(9))
    gallery((131, 48))
    assert gallery() == 1 and events == [1]
    assert gallery() is None
    gallery((280, 190))
    gallery((280, 22))
    for k in range(5):
        gallery((280, 22))
    # Four pixels of the preceding row are still visible at the top.
    assert gallery() is None and pictures.calls == list(range(3, 15)), pictures.calls
    gallery((265, 48))
    assert gallery() == 8 and events == [1, 8]
    pictures.n = 2
    assert gallery() is None and pictures.calls == [0, 1]
    # Every source, including temporaries, is retained until present. Neither
    # the Python thumbnail provider nor the render pass holds it afterwards.
    if hasattr(image, "_owners"):
        assert image._owners == 1
        with ui.frame():
            ui.gallery([image]*3)
            assert image._owners == 4
        assert image._owners == 1
    with ui.frame():
        ui.gallery(Lazy(lambda i: vg.ImageBuffer.from_bytes(bytes((10+i, 45, 87))*64, 8, 8, "bgr")))
        gc.collect()
    assert ui._blank.data[(42*320+130)*3] == 11
    original = pictures.get
    pictures.get = lambda i: image if i == 0 else None
    reject(gallery)
    pictures.get = lambda i: ui.checkbox("forbidden")
    reject(gallery)
    pictures.get = original
    assert gallery() is None
    if hasattr(image, "_owners"):
        assert image._owners == 1
    print("PASS virtual gallery, visible-only reads, transient buffers, partial rows and failure recovery")


def test_histogram():
    ui = vg.GUI()
    w, h = 16, 8
    for fmt, order in (("bgr", "bgr"), ("rgb", "rgb"), ("rgba8888", "rgba"), ("gray", "y")):
        rgb = [dict(r=(i*5)%256, g=255-i, b=(i*7)%256, a=i, y=i*2) for i in range(w*h)]
        raw = bytes(p[c] for p in rgb for c in order)
        image = vg.ImageBuffer.from_bytes(raw, w, h, fmt)
        for roi, stride, bins in ((None, 1, 32), ((3, 2, 11, 4), 3, 11), ((15, 7, 1, 1), 4, 192)):
            x, y, width, height = roi or (0, 0, w, h)
            for channel in ("luma", "r", "g", "b"):
                counts = [0]*bins
                for j in range(y, y+height, stride):
                    for i in range(x, x+width, stride):
                        p = rgb[j*w+i]
                        level = p["y"] if fmt == "gray" else p.get(
                            channel, (77*p["r"]+150*p["g"]+29*p["b"]+128)//256)
                        counts[level*bins//256] += 1
                with ui.frame():
                    measured = ui.histogram(image, bins=bins, roi=roi, stride=stride, channel=channel)
                assert measured == counts, (fmt, roi, stride, bins, channel)
    def check(opt):
        with ui.frame():
            ui.histogram(image, **opt)
    for opt in (dict(roi=(0, 0, 1, 0)), dict(roi=(-1, 0, 1, 1)), dict(roi=(10, 7, 9, 1)),
                dict(roi=(1, 0, 2**31-1, 1)), dict(bins=1), dict(bins=193), dict(stride=0),
                dict(stride=65), dict(channel="bad")):
        reject(lambda: check(opt))
    print("PASS 48 histogram references including RGB/BGR/gray/RGBA, sampling, ROI and channel order")


def test_files():
    ui = vg.GUI()
    events, scans = [], []
    with tempfile.TemporaryDirectory(prefix="visiong-picker-") as root:
        for name in ("z.jpg", "ignore.txt", "A.JPG", ".secret.jpg"):
            with open(os.path.join(root, name), "wb") as f:
                f.write(b"probe")
        os.mkdir(os.path.join(root, "directory.jpg"))
        os.symlink(os.path.join(root, "A.JPG"), os.path.join(root, "link.jpg"))
        scandir = os.scandir
        def observe(path):
            scans.append(path)
            return scandir(path)
        def draw(pt=(), directory=root, suffix=".jpg", page="test"):
            with ui.frame(touch=pt, page=page, dt=.02):
                return ui.file_picker("Test", directory, suffixes=suffix, on_select=events.append)
        os.scandir = observe
        try:
            for _ in range(50):
                assert draw() is None
            assert not scans
            draw((93, 26))
            draw()
            assert scans == [root] and ui._editor.options == ("A.JPG", "z.jpg")
            for _ in range(12):
                assert draw() is None
            assert scans == [root]
            draw((82, 115))
            assert draw() is None
            assert draw() == os.path.join(root, "z.jpg")
            assert draw() is None and events == [os.path.join(root, "z.jpg")]
            for mode in ("cancel", "page", "source", "empty", "missing"):
                opts = dict(suffix=".bin" if mode == "empty" else ".jpg",
                            directory=os.path.join(root, "missing") if mode == "missing" else root)
                draw((90, 22), **opts)
                draw(**opts)
                if mode == "cancel":
                    draw((300, 20))
                    draw()
                if mode == "page":
                    draw(page="different")
                if mode == "source":
                    draw(suffix=".txt")
                assert draw() is None and ui._editor is None and len(events) == 1, mode
            assert len(scans) == 6
        finally:
            os.scandir = scandir
    print("PASS picker scans on open only, filters, symlink exclusion, cancellation and stale source")


def test_text():
    lines = Lazy(lambda i: str(i))
    ui = vg.GUI()
    with ui.frame():
        ui.text("第一行\r\n第二行\n\n" + "测量可用宽度"*200, max_lines=3)
        ui.log(lines, rows=3, offset=2)
        ui.spinner("正在加载")
    assert lines.calls == [99995, 99996, 99997], lines.calls
    with ui.frame():
        ui.log(deque(["one", "two"]), offset=500)
    for bad in (lambda: ui.text("A"*16385), lambda: ui.text("ok", max_lines=0),
                lambda: ui.text("B", align="north"), lambda: ui.log([], rows=33),
                lambda: ui.log([], offset=-1), lambda: ui.wheel([]),
                lambda: ui.radio(range(18)), lambda: ui.dpad(rect=(4, 4, 12, 12)),
                lambda: ui.gallery([], columns=0), lambda: ui.gallery([], fit="bad")):
        def invalid():
            with ui.frame():
                bad()
        reject(invalid)
    with ui.frame():
        ui.text("能恢复正常绘制")
    print("PASS bounded log tail, multiline UTF-8, invalid parameters and frame recovery")


def test_render():
    for w, h in ((320, 240), (240, 320), (480, 320), (800, 480)):
        a, b = vg.GUI(w, h), vg.GUI(w, h, cache=False)
        for i in range(96):
            for g in (a, b):
                with g.frame(page=str(i//24), title="Test"):
                    r = i % 24
                    if i < 24:
                        g.checkbox("Checkbox", r%2 == 0)
                        g.radio(["自动", "Indoor", "无光"], (r//2)%3)
                        g.collapse("Advanced", r%3 == 1)
                    elif i < 48:
                        g.row(2, min(h-60, 170))
                        g.dpad()
                        g.wheel(range(32), r)
                        g.text("双列布局与单行\nNext row")
                    elif i < 72:
                        g.text("Hello 世界 This message wraps. "*(1+r%6), max_lines=3, muted=r%2 == 1)
                        g.log(["log %d" % k for k in range(r)], rows=3)
                        g._control((5, h-44, 155, 40)).spinner("Working", r%12, "accent")
                    else:
                        g.text("摄像头 " + "图像传输 "*(r%4), rect=(w-102, 56, 97, 62))
                        g.text("left right center", align=("left", "center", "right")[r%3],
                               rect=(5, h-54, w-10, 48))
                        g.radio(("A", "B"), r%2, rect=(5, 46, w-130, 84))
            assert a._blank.data == b._blank.data, (w, h, i)
        assert a.stats()["cache_bytes"] <= 24*1024
        print("PASS extra dirty/full render", w, h, "frames", a.stats()["frames"], flush=True)


def test_perf():
    def rss():
        with open("/proc/self/status") as f:
            return int(f.read().split("VmRSS:")[1].split()[0])
    ui = vg.GUI()
    img = vg.ImageBuffer.from_bytes(bytes(range(256))*2700, 640, 360, "bgr")
    thumb = vg.ImageBuffer.from_bytes(bytes(range(256))*54, 96, 48, "bgr")
    gallery = Lazy(lambda i: thumb)
    log = Lazy(lambda i: str(i))
    def form(i):
        with ui.frame(page="form"):
            ui.checkbox("HDR")
            ui.collapse("More")
            log.calls.clear()
            ui.log(log, rows=3)
            ui.spinner("Working")
    def grid(i):
        with ui.frame(page="gallery"):
            gallery.calls.clear()
            ui.gallery(gallery)
    def histogram(i, stride):
        with ui.frame(page="hist"):
            hist = ui.histogram(img, stride=stride)
            assert sum(hist) == (640//stride)*(360//stride)
    jobs = [("form-log-spinner", form), ("gallery-100000", grid),
            ("histogram-640x360-s1", lambda i: histogram(i, 1)),
            ("histogram-640x360-s4", lambda i: histogram(i, 4))]
    for name, draw in jobs:
        costs = []
        for n in range(130):
            start = time.monotonic_ns()
            draw(n)
            if n >= 10:
                costs.append((time.monotonic_ns()-start)/1e6)
        costs.sort()
        print("BENCH", name, "frames", len(costs), "p50/p95 ms",
              round(costs[60], 4), round(costs[114], 4), flush=True)
    gc.collect()
    before = rss()
    for n in range(2000):
        jobs[n%4][1](n)
    gc.collect()
    delta = rss()-before
    print("BENCH rotating-widgets 2000 frames RSS delta KiB", delta, flush=True)
    assert delta < 2048 and len(gallery.calls) == 9 and len(log.calls) == 3
    print("PASS extra widget performance")


if __name__ == "__main__":
    if hasattr(signal, "alarm"):
        signal.alarm(120)
    for test in (test_form, test_motion, test_gallery, test_histogram, test_files,
                 test_text, test_render, test_perf):
        print("TEST", test.__name__, flush=True)
        test()
    print("PASS GUI extra controls")
