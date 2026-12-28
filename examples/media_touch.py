# SPDX-License-Identifier: LGPL-3.0-or-later
"""点击图传下方切换原图和骨架。画面为 320×240，素材输出选择跟随脚本。"""
import visiong as vg

model = vg.NPU("yolo11_pose", "model/yolo11/pose/yolo11n-pose_320.rknn", box=0.35)
mode = 1
with vg.Camera(320, 240, format="bgr") as camera, vg.GUI.screen(fps=0) as ui:
    while True:
        frame = camera.snapshot()
        if mode:
            model.infer(frame, draw=True)
        with ui.frame(frame, overlay=True):
            if ui.button(icon="close", rect=(270, 6, 44, 44)):
                break
            mode = ui.tabs(["原图", "骨架"], mode, rect=(44, 188, 232, 44))
