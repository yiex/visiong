# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deterministic widget, dirty-region and bounded-cache checks, no touch panel needed."""
import gc
import math
import os
import time

import visiong as vg


def rejected(fn):
    try:
        fn()
    except (ValueError, TypeError, RuntimeError, OverflowError):
        return
    raise AssertionError("Invalid control accepted")


def widgets():
    ui = vg.GUI()
    events = []

    def controls(point=(), dt=.02, page="controls"):
        with ui.frame(touch=point, dt=dt, page=page):
            mode = ui.nav(("监控", "设置", "控制"), icons=("home", "settings", "grid"))
            gain = ui.stepper("增益", min=0, max=1, step=.1, default=.2, on_change=events.append)
            rgb = ui.color(["#e4f5ff", 0x8f91ff, (55, 88, 215)])
            clicked = ui.item("设置", icon="settings")
            scrolled = ui.scroll_y
            ui.tile("详情", "调校", selected=True, icon="chip")
        return mode, gain, rgb, clicked, scrolled

    def tap(x, y):
        controls((x, y))
        return controls()
    assert controls()[:3] == (0, .2, (228, 245, 255))
    assert tap(283, 36)[1] == .3 and events == [.3]
    assert tap(168, 36)[1] == .2
    controls((284, 34))
    for _ in range(18):
        held = controls((284, 34), .18)[1]
    assert held == 1 and controls()[1] == 1 and len(events) == 10, events
    controls((164, 30))
    controls([(164, 30), (190, 55)])
    assert controls()[1] == 1
    assert tap(158, 87)[2] == (143, 145, 255)
    assert tap(84, 143)[3] and not controls()[3]
    assert tap(247, 220)[0] == 2
    controls((80, 214))
    controls((80, 60))
    assert controls()[4] == 0
    assert controls(page="other")[1] == .2
    assert controls()[1] == 1
    ui.reset()
    assert controls()[:2] == (0, .2)

    def pad(pt=(), page="joystick"):
        with ui.frame(touch=pt, dt=.02, page=page):
            xy = ui.joystick(deadzone=.1)
            for _ in range(4):
                ui.label("控制")
            assert not ui.swipe and not ui.scroll_y
            return xy
    assert pad((160, 89)) == (0, 0)
    assert pad((160, 20)) == (0, 1)
    x, y = pad((245, 167))
    assert .999 < math.hypot(x, y) < 1.001 and x > 0 and y < 0
    assert pad() == (0, 0)
    pad((138, 99))
    assert pad([(138, 99), (100, 19)]) == (0, 0)
    pad()
    pad((187, 99))
    assert pad((222, 99), "new") == (0, 0)
    assert pad() == (0, 0)
    print("PASS stepper repeat, palette, page state, nav capture, joystick clamp and release")


def popups():
    ui = vg.GUI()
    calls = []
    choices = tuple(f"模型 {i}" for i in range(20))

    def paint(pt=(), page="menu", show=True, enabled=True, options=choices):
        with ui.frame(touch=pt, page=page, dt=.016):
            val = ui.select("选择网络", options, on_change=calls.append) if show else None
            clear = ui.button("恢复", style="danger", enabled=enabled,
                              confirm="恢复默认配置？\n该操作会清空本页选项。")
            under = ui.button("底层按钮")
            assert not under, "touch leaked from popup"
            return val, clear

    def tap(x, y):
        paint((x, y))
        return paint()
    tap(88, 25)
    assert ui._editor
    tap(100, 114)  # 2nd item
    assert not calls
    assert paint()[0] == choices[1] and calls == [choices[1]]
    assert paint()[0] == choices[1] and len(calls) == 1
    tap(95, 25)
    paint((70, 200))
    paint((70, 56))
    paint()
    assert ui._editor.offset > 110 and len(calls) == 1
    tap(76, 70)
    assert paint()[0] == choices[3] and len(calls) == 2
    tap(75, 25)
    tap(302, 18)
    assert not ui._editor and paint()[0] == choices[3]
    tap(75, 25)
    paint(show=False)
    assert not ui._editor
    tap(75, 25)
    paint(page="other")
    assert not ui._editor
    paint()
    assert not tap(97, 84)[1] and ui._editor
    assert not tap(67, 168)[1] and not ui._editor
    assert not paint()[1]
    assert not tap(97, 84)[1]
    assert not tap(229, 168)[1] and paint()[1] and not paint()[1]
    tap(97, 84)
    assert not paint(enabled=False)[1] and not ui._editor
    tap(97, 84)
    tap(229, 168)
    assert not paint(page="other")[1] and not paint()[1]
    print("PASS modal selection, drag, cancellation, confirmation, disabled and page changes")


def dashboard(ui, label, v, series):
    ui.nav(["状态", "模型", "调节"], icons=["pulse", "chip", "settings"])
    ui.row((3, 2), height=65)
    ui.metric("神经网络", label, "MHz", icon="chip")
    ui.metric("温度", 39, "°C", icon="thermometer", tone="warning")
    ui.row((2, 1), height=102)
    ui.chart("推理耗时", series, max=60, min=0, tone="info", unit=" ms")
    ui.gauge("负载", v, unit="%", tone="success")
    ui.badge("运行中", "success", icon="check")
    ui.section("更多", "详情")
    ui.item("显示", "已打开", icon="sun")
    ui.tile("预览", "图像", icon="camera")
    ui.stepper("阈值", min=0, max=10)
    ui.color()


def damage():
    for width, height in ((320, 240), (240, 320), (480, 320), (480, 480)):
        options = dict(width=width, height=height, scale=1, font_size=18, gap=4)
        a, b = vg.GUI(**options), vg.GUI(**options, cache=False)
        def draw(i, v=65, pt=(), series=(30, 20, 35, 17, 12), page="same"):
            for ui in (a, b):
                with ui.frame(touch=pt, page=page, dt=.02):
                    dashboard(ui, i, v, series)
            x, y = a._blank.data, b._blank.data
            if x != y:
                first = next(z for z in range(len(x)) if x[z] != y[z])
                raise AssertionError(("damage", width, height, i, first//3 % width,
                                      first//(width*3), a.stats()))
        draw(430)
        draw(430)
        assert a.stats()["skipped"] == 1, a.stats()
        draw(437)
        assert a.stats()["pixels"] < width*height//3 and a.stats()["partial"] == 1, a.stats()
        for i in (1, 444, 5432, 0, "----", "最小值", "超长数值测试 1200"):
            draw(i)
        for v in (0, 1, 20, 80, 100, 150, -1):
            draw("123", v)
        for i in range(18):
            draw("NPU", series=[(k*7+i)%50 for k in range(i+1)])
        for theme in ("dark", "ocean", "light", "plum", "sand"):
            for ui in (a, b):
                ui.configure(theme=theme, margin=7, gap=3, radius=9)
            for pt in ((84, 161), (85, 118), (86, 30), (), (), ()):
                draw("摄像头", pt=pt, page=theme)
        # An external image can change outside the GUI. Always repaint it.
        img = vg.ImageBuffer.create(width, height, "bgr")
        for overlay in (True, False):
            for _ in range(2):
                with a.frame(img, [], overlay=overlay):
                    a.badge("动态", "info")
                assert a.stats()["pixels"] == width*height
        draw(598)
        assert a.stats()["pixels"] == width*height
        assert b.stats()["skipped"] == b.stats()["partial"] == 0
        print("PASS pixel equivalence", width, height, a.stats())


def limits():
    ui = vg.GUI()
    rejected(lambda: vg.GUI(theme="neon"))
    rejected(lambda: vg.GUI(accent="#fff"))
    rejected(lambda: vg.GUI(font_size=50))
    rejected(lambda: ui.configure(radius=-1))
    rejected(lambda: ui.configure(gap=50))
    rejected(lambda: ui.configure(scale=float("nan")))
    def draw(fn):
        with ui.frame():
            fn()
    for fn in (lambda: ui.row([2, 0]), lambda: ui.row([]), lambda: ui.row([1, 1000]),
               lambda: ui.color([]), lambda: ui.color([0, 0]), lambda: ui.badge("X", "bad"),
               lambda: ui.stepper("X", step=0), lambda: ui.select("X", []),
               lambda: ui.select("X", ["A", "A"]), lambda: ui.nav(["A", "B"], icons=["home"]),
               lambda: ui.chart("X", [math.nan, 2]), lambda: ui.chart("X", 2, history=1000),
               lambda: ui.gauge("X", math.inf), lambda: ui.joystick(deadzone=1),
               lambda: (ui.label("X"), ui.nav(["A", "B"]))):
        rejected(lambda: draw(fn))
    for i in range(270):
        with ui.frame(page=str(i)):
            ui.chart("A", 1)
            ui.select("B", ["选项"])
    assert ui.stats()["states"] == 256 and ui.stats()["histories"] == 8
    ui.reset()
    assert ui.stats()["histories"] == 7
    for i in range(128):
        with ui.frame():
            for n in range(5):
                ui.metric("缓存切换", "".join(chr(0x4e00+i*20+n*4+j) for j in range(4)))
        s = ui.stats()
        assert s["glyphs"] <= 512 and s["glyph_bytes"] <= 128*1024 and s["cache_bytes"] <= 24*1024
    print("PASS limits and cache turnover", ui.stats())


def stress(count=1200):
    def rss():
        with open("/proc/self/status") as f:
            return int(f.read().split("VmRSS:")[1].split()[0])
    ui = vg.GUI(480, 320, theme="ocean", scale=1, font_size=19)
    def draw(i):
        with ui.frame(title="推理", dt=.02):
            dashboard(ui, 485+i%12, 66, (23, 11, 44, 17, 22, 31))
    for i in range(50):
        draw(i)
    gc.collect()
    start, before = time.monotonic(), rss()
    for i in range(count):
        draw(i)
    us = (time.monotonic()-start)*1e6/count
    gc.collect()
    delta = rss()-before
    assert delta < 2048, delta
    assert ui.stats()["partial"] >= count-1, ui.stats()
    print("PASS dashboard stress", count, round(us, 1), "us/frame", delta, "KiB RSS delta", ui.stats())


if __name__ == "__main__":
    widgets()
    popups()
    damage()
    limits()
    stress()
    print("PASS touch widgets")
