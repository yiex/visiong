# SPDX-License-Identifier: LGPL-3.0-or-later
"""检测直线段。提高 distance_threshold 可过滤较短的线段。"""
import os

import visiong as vg

root = os.getenv("VISIONG_MODEL_DIR", "model")
model = vg.NPU("mlsd", os.path.join(root, "mlsd", "mlsd_320_tiny.rknn"))

with vg.Camera(640, 360, "bgr") as camera, vg.Display(latest=True) as display:
    while True:
        image = camera.snapshot_latest()
        lines = model.infer_lines(image, score_threshold=0.25, distance_threshold=30)
        for line in lines[:40]:
            image.draw_line(round(line.x1), round(line.y1), round(line.x2), round(line.y2),
                            color=(0, 255, 0), thickness=2)
        display.display(image)
