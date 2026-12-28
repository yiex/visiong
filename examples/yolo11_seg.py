# SPDX-License-Identifier: LGPL-3.0-or-later
"""YOLO11n 实例分割。只需复制对应模型，不需要另传标签文件。"""
import os

import visiong as vg

SIZE = 320  # 换成 640 可以保留更多细节，需要相应的模型文件
root = os.getenv("VISIONG_MODEL_DIR", "model")
path = os.path.join(root, "yolo11", "seg", f"yolo11n-seg_{SIZE}.rknn")
model = vg.NPU("yolo11_seg", path, box=0.35)

with vg.Camera(640, 360) as camera, vg.Display(latest=True) as display:
    while True:
        image = camera.snapshot_latest()
        objects = model.infer(image, draw=True)
        # 每个目标的掩膜在 obj.mask 中，左上角由 obj.box 给出。仅预览时无需遍历 objects。
        display.display(image)
