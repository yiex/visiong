# SPDX-License-Identifier: LGPL-3.0-or-later
"""Replay VisionG vision widgets off-screen. No camera or GUI server required."""
import gc
import math
import os
import signal
import time
import visiong as vg


def reject(fn):
    try:
        fn()
    except (ValueError, RuntimeError, OverflowError, TypeError, IndexError):
        return
    raise AssertionError("unexpected success")


def states():
    ui = vg.GUI()
    changes = []
    def many(pt=()):
        with ui.frame(touch=pt, dt=.02):
            result = ui.switch("important", on_change=changes.append)
            for k in range(300):
                ui.switch(str(k))
            return result
    assert not many()
    assert not many((27, 26))
    assert many() and many() and many()
    assert changes == [True] and ui.stats()["edits"] == 1
    assert ui.stats()["states"] == 256 and not ui.stats()["state_evictions"]
    for i in range(300):
        with ui.frame(page=str(i)):
            ui.slider("seed", default=1)
    assert many()
    ui.reset()
    assert not many()
    tiny = vg.GUI(state_limit=2)
    for i in range(3):
        for pt in ((25, 27), ()):
            with tiny.frame(touch=pt, page=str(i), dt=.02):
                tiny.switch("changed")
    assert tiny.stats()["states"] == 2 and tiny.stats()["state_evictions"] == 1
    for bad in (True, 0, -1, 1.5, 16385):
        reject(lambda: vg.GUI(state_limit=bad))
    print("PASS bounded edit retention, reset and explicit overflow metrics")


class Rows:
    def __init__(self, n):
        self.n = n
        self.calls = []
        self.prefix = "File "

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        assert 0 <= i < self.n, i
        self.calls.append(i)
        return self.prefix + str(i), str(i+1) + " KB", "folder"


def lists():
    ui = vg.GUI()
    rows = Rows(100000)
    events = []
    def page(pt=(), name="library"):
        rows.calls.clear()
        with ui.frame(page=name, touch=pt, dt=.02):
            idx = ui.list(rows, on_select=events.append)
            y = ui.scroll_y
        assert len(rows.calls) <= 6, rows.calls
        return idx, y
    assert page() == (None, 0) and rows.calls == [0, 1, 2, 3, 4]
    page((75, 25))
    assert page()[0] == 0 and events == [0]
    assert page()[0] is None and events == [0]
    page((75, 25))
    rows.prefix = "Other "
    assert page()[0] is None
    page((80, 205))
    page((80, 99))
    for _ in range(5):
        page((80, 99))
    # Four pixels of row 1 remain above the first complete row (index 2).
    assert page() == (None, 106) and rows.calls == [1, 2, 3, 4, 5, 6]
    assert page(name="detail") == (None, 0)
    assert page() == (None, 106) and rows.calls == [1, 2, 3, 4, 5, 6]
    page((50, 30))
    assert page() == (2, 106) and events == [0, 2]
    rows.n = 1
    assert page() == (None, 0) and rows.calls == [0]
    rows.n = 100000
    page((100, 200))
    page((100, 90))
    page()
    ui.reset("library")
    assert page() == (None, 0)
    rows.n = 0
    assert page()[0] is None and not rows.calls
    rows.n = 2
    with ui.frame(page="mixed"):
        ui.section("Models")
        ui.list(rows, key="A", height=44)
        ui.list(["Row"], key="B", icon="camera")
        ui.button("OK")
    # One frame may not run a provider twice or consume a generator by accident.
    class Fail:
        def __len__(self):
            return 10
        def __getitem__(self, i):
            raise IndexError(i)
    for bad in [None, "abc", {"a": 1}, (n for n in range(3)), [()], [(1, 2, 3, 4)], Fail(), Rows(100000000)]:
        def draw():
            with ui.frame():
                ui.list(bad)
        reject(draw)
    assert page() == (None, 0)
    print("PASS visible-only list, stable index, page history, lazy error recovery")


def gestures():
    ui = vg.GUI()
    calls = []
    def f(pt=(), box=True, rect=None, page="live"):
        with ui.frame(touch=pt, page=page, dt=.02):
            if ui.button("Back", rect=(265, 5, 50, 41)):
                return "button"
            result = (ui.roi if box else ui.point)(rect=rect, on_select=calls.append)
            if box and result:
                assert not ui.swipe
            return result
    def drag(a, b, rect=None):
        assert f(a, rect=rect) is None
        assert f(b, rect=rect) is None
        return f(rect=rect)
    assert drag((256, 200), (21, 10)) == (21, 10, 236, 191)
    assert f() is None and len(calls) == 1
    assert drag((0, 0), (319, 239)) == (0, 0, 320, 240)
    assert drag((1, 20), (299, 21)) is None
    assert drag((50, 50), (51, 51)) is None
    assert drag((70, 78), (310, 239), (50, 60, 100, 90)) == (70, 78, 80, 72)
    assert drag((45, 78), (150, 140), (50, 60, 100, 90)) is None
    f((282, 22))
    assert f() == "button"
    assert drag((282, 22), (201, 191)) is None
    f((22, 35))
    f((122, 105))
    f([(10, 14), (54, 77)])
    f((129, 131))
    assert f() is None
    f((20, 20))
    f((120, 120))
    assert f(page="other") is None and f() is None
    f((29, 80), False)
    assert f(box=False) == (29, 80) and f(box=False) is None
    f((29, 80), False)
    f((101, 83), False)
    assert f(box=False) is None
    assert calls[-1] == (29, 80)
    # Disappearing controls cannot react to a later lift.
    f((20, 77), False)
    with ui.frame(touch=(22, 78), page="live", dt=.02):
        ui.label("hidden")
    assert f(box=False) is None
    f((20, 77))
    with ui.frame(touch=(120, 130), page="live", dt=.02):
        ui.label("hidden")
    assert f() is None
    f((34, 50))
    f((100, 130), rect=(10, 0, 300, 240))
    assert f() is None
    # The selection plane cannot carry a vertical drag into a long page.
    for pt in [(100, 185), (55, 47), (), (), ()]:
        with ui.frame(touch=pt, dt=.02, page="overlay"):
            ui.roi(rect=(0, 0, 320, 240))
            ui.list(range(200))
            assert ui.scroll_y == 0
    print("PASS point and ROI bounds, reverse drag, button priority, cancellation and gesture ownership")


def ranges():
    ui = vg.GUI()
    changes = []
    def draw(pt=(), initial=(20, 80), **options):
        with ui.frame(touch=pt, dt=.02):
            a, b = ui.range_slider("range", default=initial, on_change=changes.append,
                                   rect=(10, 8, 300, 60), **options)
            assert not ui.swipe
            assert a <= b
            return a, b
    assert draw() == (20, 80)
    draw((80, 53))
    assert draw((159, 53)) == (49, 80)
    assert draw((303, 54)) == (80, 80)
    assert draw() == (80, 80)
    draw((241, 52))
    assert draw((144, 51))[0] < 50
    draw()
    draw((13, 51))
    assert draw() == (0, 80)
    draw((302, 51))
    assert draw() == (0, 100)
    n = len(changes)
    draw((76, 43))
    draw((72, 146))
    assert draw() == (0, 100) and len(changes) == n
    ui.reset()
    for _ in range(30):
        draw((80, 53))
    assert draw((159, 53)) == (49, 80)
    assert draw() == (49, 80)
    ui.reset()
    options = dict(initial=(-.2, .7), min=-1, max=1, step=.1)
    assert draw(**options) == (-.2, .7)
    draw((160, 48), **options)
    v = draw(**options)
    assert v == (0, .7), v
    ui.reset()
    for lo, hi, step in [(-.17, .97, .1), (0., 4e-11, 1e-12), (1e6, 1e6+1., .0001)]:
        ui.reset()
        kwargs = dict(initial=(lo, hi), min=lo, max=hi, step=step)
        n = len(changes)
        assert draw(**kwargs) == (lo, hi) and len(changes) == n
        draw((57, 44), **kwargs)
        left, right = draw(**kwargs)
        assert lo < left < right == hi
        assert draw(**kwargs) == (left, right) and len(changes) == n+1
    ui.reset()
    reject(lambda: draw(initial=(-1e308, 1e308), min=-1e308, max=1e308))
    reject(lambda: draw(step=1e-18))
    reject(lambda: draw(initial=(10**18, 10**18+1024), min=10**18, max=10**18+1024))
    for pair in ((5,), (5, 2), (1, math.nan), (0, 101)):
        reject(lambda: draw(initial=pair))
    for s in (0, -1, math.nan, math.inf):
        reject(lambda: draw(step=s))
    print("PASS range slider handles, overlap, direction, step, limits and callbacks")


def pixels():
    # Pixel centers sampled by image(select='point') must name the displayed
    # source pixel even if the view includes letterboxing or a center crop.
    w, h = 32, 16
    raw = bytes(c for y in range(h) for x in range(w) for c in (x, y, 207))
    source = vg.ImageBuffer.from_bytes(raw, w, h, "bgr")
    ui = vg.GUI()
    def hit(pt=(), mode="point", fit="contain", rect=(20, 20, 140, 140)):
        with ui.frame(touch=pt, dt=.02):
            return ui.image(source, fit=fit, select=mode, rect=rect)
    def sample(pt):
        x, y = pt
        offset = (y*320+x)*3
        return tuple(ui._blank.data[offset:offset+3])
    for fit, expected in (("contain", (0, 0, 32, 16)), ("cover", (8, 0, 16, 16)), ("stretch", (0, 0, 32, 16))):
        hit(fit=fit)
        for coord in ((20, 55), (110, 81), (159, 124)):
            hit(coord, fit=fit)
            x, y = hit(fit=fit)
            assert sample(coord) == (x, y, 207), (fit, coord, x, y, sample(coord))
        hit((20, 55 if fit == "contain" else 20), "roi", fit)
        hit((159, 159), "roi", fit)
        assert hit((), "roi", fit) == expected
    hit((40, 28))
    assert hit() is None
    for fmt, rgb, bgr in [("rgb", [1, 10, 100], (100, 10, 1)), ("bgr", [2, 14, 120], (2, 14, 120)),
                          ("gray", [57], (57, 57, 57)), ("rgba8888", [99, 50, 26, 255], (26, 50, 99))]:
        img = vg.ImageBuffer.from_bytes(bytes(rgb)*8*8, 8, 8, fmt)
        with ui.frame():
            ui.image(img, rect=(-8, -8, 28, 28))
        assert sample((1, 4)) == bgr, (fmt, sample((1, 4)))
    # Changing the source geometry while dragging invalidates a pending
    # selection even when the preview itself stays at exactly the same size.
    def resize(src, pt=()):
        with ui.frame(touch=pt, dt=.02):
            return ui.image(src, fit="stretch", select="roi", rect=(0, 0, 200, 200))
    resize(source, (10, 10))
    resize(source, (66, 80))
    assert resize(img) is None
    # Compare zero-copy use, dynamic content and command ordering with a full repaint.
    a, b = vg.GUI(), vg.GUI(cache=False)
    image = vg.ImageBuffer.create(48, 32, "bgr")
    for i in range(60):
        z = i % 255
        if hasattr(image, "_fill"):
            image._fill(z)
        else:
            image.draw_rectangle(0, 0, 48, 32, color=(z, z, z), fill=True)
        for g in (a, b):
            with g.frame():
                g.image(image, rect=(27, 16, 97, 66), fit="stretch")
                g.image(source, rect=(42, 34, 41, 67), fit="cover")
                g.button("On top", rect=(64, 40, 88, 42))
        assert a._blank.data == b._blank.data, i
        assert a._blank.data[(20*320+32)*3] == z
    assert a.stats()["partial"] >= 58 and a.stats()["pixels"] == 97*85, a.stats()
    def invalid(**kw):
        with ui.frame():
            ui.image(source, **kw)
    for kw in (dict(fit="unknown"), dict(select="bad"), dict(min_size=0), dict(on_select=print)):
        reject(lambda: invalid(**kw))
    if hasattr(source, "_owners"):
        assert source._owners == 1
        try:
            with ui.frame():
                ui.image(source)
                assert source._owners == 2
                raise ValueError("aborted")
        except ValueError:
            pass
        assert source._owners == 1
    with ui.frame():
        ui.image(vg.ImageBuffer.from_bytes(raw, w, h, "bgr"))
    print("PASS packed image channels, clipping, scale mapping, storage lifetime and damage")


def edges():
    """Check half-scale NEON blocks, scalar tails and clipped channel conversion."""
    ui = vg.GUI()
    count = 0
    for half in (1, 4, 7, 8, 9, 15, 16, 17, 63, 64, 65):
        for odd in (0, 1):
            w, h = half*2 + odd, 25
            raw = bytes(c for j in range(h) for i in range(w) for c in (i, j, 113))
            src = vg.ImageBuffer.from_bytes(raw, w, h, "bgr")
            for x0 in (0, -3, 315):
                with ui.frame():
                    ui.image(src, rect=(x0, -1, half, 13), fit="stretch")
                canvas = ui._blank.data
                for y in (0, 5, 11):
                    for x in range(max(0, x0), min(x0+half, 320)):
                        at = (320*y+x)*3
                        expected = ((2*(x-x0)+1)*w//(half*2), (2*(y+1)+1)*h//26, 113)
                        assert tuple(canvas[at:at+3]) == expected, (w, x, y, x0)
                count += 1
            with ui.frame():
                hist = ui.histogram(src, channel="b", bins=128, roi=(1, 1, w-1, h-1))
            ref = [0] * 128
            for i in range(1, w):
                ref[i//2] += h-1
            assert hist == ref
    print("PASS", count, "odd/even scaling, crop offsets, histogram vector tails")


def performance():
    def rss():
        with open("/proc/self/status") as f:
            return int(f.read().split("VmRSS:")[1].split()[0])
    def measure(name, draw, count):
        for _ in range(12):
            draw()
        values = []
        for _ in range(count):
            start = time.monotonic_ns()
            draw()
            values.append((time.monotonic_ns()-start)/1e6)
        values.sort()
        print("BENCH", name, "frames", count, "p50/p95 ms",
              round(values[count//2], 4), round(values[int(.95*count)], 4), flush=True)
        return values[count//2]
    rows = [("Image %05d" % n, "128 KB", "folder") for n in range(1024)]
    ui = vg.GUI()
    def manual():
        with ui.frame():
            for label, detail, icon in rows:
                ui.item(label, detail, icon=icon)
    def virtual():
        with ui.frame():
            ui.list(rows)
    manual()
    ref = ui._blank.data
    virtual()
    assert ui._blank.data == ref
    a = measure("manual-1024", manual, 30)
    b = measure("virtual-1024", virtual, 160)
    assert b*4 < a, (a, b)
    src = vg.ImageBuffer.create(640, 360, "bgr")
    def dashboard():
        with ui.frame(page="preview"):
            ui.image(src, rect=(10, 10, 192, 108))
            ui.range_slider("L", 0, 255, default=(50, 155), rect=(10, 124, 300, 60))
    measure("image-640x360-to-192x108-and-range", dashboard, 180)
    gc.collect()
    before = rss()
    for n in range(1600):
        (dashboard if n & 1 else virtual)()
    gc.collect()
    delta = rss()-before
    print("BENCH alternating-list-image 1600 frames RSS delta KiB", delta, flush=True)
    assert delta < 2048 and ui.stats()["cache_bytes"] <= 24*1024
    print("PASS GUI vision performance")


if __name__ == "__main__":
    if hasattr(signal, "alarm"):
        signal.alarm(90)
    for fn in (states, lists, gestures, ranges, pixels, edges, performance):
        print("TEST", fn.__name__, flush=True)
        fn()
    print("PASS GUI vision widgets")
