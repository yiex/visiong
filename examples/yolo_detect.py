# SPDX-License-Identifier: LGPL-3.0-or-later
"""COCO 目标检测。将 FAMILY 设为 yolov5 可使用对应的 YOLOv5n 模型。"""
import os

import visiong as vg

FAMILY = "yolo11"
folder = os.path.join(os.getenv("VISIONG_MODEL_DIR", "model"), FAMILY, "coco80")
model = vg.NPU(FAMILY, os.path.join(folder, f"{FAMILY}n_coco80_640.rknn"),
               os.path.join(folder, "coco_80_labels_list.txt"), box=0.5)

with vg.Camera(640, 360, "bgr") as camera, vg.Display(latest=True) as display:
    while True:
        image = camera.snapshot_latest()
        model.infer(image, draw=True)
        display.display(image)
