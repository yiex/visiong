# SPDX-License-Identifier: LGPL-3.0-or-later
"""点输入框编辑，勾号确认，叉号取消。长按退格可清空。"""
import visiong as vg

with vg.GUI.screen() as ui:
    while True:
        with ui.frame(title="识别设置", action="退出"):
            if ui.action:
                break
            name = ui.input("相册名称", default="Photo", max_length=16)
            score = ui.number("阈值", min=0, max=1, default=0.35, decimals=2)
            save = ui.switch("保存图片", default=True)
            if ui.button("应用", primary=True):
                print(name, score, save)
                ui.toast("已应用")
