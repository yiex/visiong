# SPDX-License-Identifier: LGPL-3.0-or-later
"""点下方标签在原图、人体姿态和实例分割之间切换。"""
import os
import visiong as vg


def load(task):
    root = os.getenv("VISIONG_MODEL_DIR", "model")
    path = os.path.join(root, "yolo11", task, f"yolo11n-{task}_320.rknn")
    return vg.NPU("yolo11_" + task, path, box=0.35)


models = [None, load("pose"), load("seg")]
mode = 1
with vg.Camera(320, 240, format="bgr") as camera, vg.GUI.screen() as ui:
    while True:
        image = camera.snapshot_latest()
        with ui.frame(image, overlay=True):
            if ui.button(icon="close", rect=(268, 6, 44, 44)):
                break
            mode = ui.tabs(["原图", "姿态", "分割"], mode, rect=(10, 188, 300, 44))
            if mode:
                models[mode].infer(image, draw=True)
