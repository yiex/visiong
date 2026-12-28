# SPDX-License-Identifier: LGPL-3.0-or-later
"""320×240 触屏取景。拖框、点选和直方图使用 640×360 原图坐标。"""
from collections import deque

import visiong as vg


mode, box = 0, None
history = deque(maxlen=64)
with vg.Camera(640, 360, format="bgr") as cam, vg.GUI.screen(fps=30) as ui:
    while True:
        with ui.frame(title="视觉调试", action="退出", page=mode):
            if ui.action:
                break
            mode = ui.nav(["框选", "选点", "亮度", "记录"], mode)
            if mode == 3:
                if not history:
                    ui.text("先在画面上拖框或点击一个点。")
                else:
                    i = ui.list(history, icon="target")
                    if i is not None:
                        ui.toast(history[i])
                continue

            frame = cam.snapshot_latest()
            if mode < 2:
                hit = ui.image(frame, select="roi" if mode == 0 else "point",
                               rect=(0, 44, 320, 153))
                if hit is not None:
                    if mode == 0:
                        box = hit
                    history.appendleft(("区域 " if mode == 0 else "坐标 ") + str(hit))
                    ui.toast(history[0])
            else:
                title = "区域亮度" if box else "整图亮度"
                ui.histogram(frame, label=title, roi=box, stride=4, rect=(8, 48, 304, 90))
                if ui.button("恢复整图", icon="refresh", enabled=box is not None,
                             rect=(8, 144, 304, 46)):
                    box = None
