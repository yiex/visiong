# SPDX-License-Identifier: LGPL-3.0-or-later
"""最小触屏例子。用 VigIDE USB 运行时，可以直接点图传画面。"""
import visiong as vg

with vg.GUI.screen() as ui:
    while True:
        with ui.frame(title="触屏示例", action="退出"):
            if ui.action:
                break
            mode = ui.tabs(["照片", "录像", "定时"])
            mirror = ui.switch("水平镜像", default=True)
            ev = ui.slider("曝光补偿", min=-2, max=2, default=0, step=0.25)
            ui.row(2)
            if ui.button("重置"):
                ui.reset()
            if ui.button("应用", icon="check", primary=True):
                print(mode, mirror, ev)
                ui.toast("已应用")
