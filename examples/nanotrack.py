# SPDX-License-Identifier: LGPL-3.0-or-later
"""在触摸屏或 VigIDE 预览中拖框选定目标，点“重选”切换目标。"""
import os

import visiong as vg

folder = os.path.join(os.getenv("VISIONG_MODEL_DIR", "model"), "nanotrack")
tracker = vg.NanoTrack(os.path.join(folder, "T_model_backbone.rknn"),
                       os.path.join(folder, "X_model_backbone.rknn"),
                       os.path.join(folder, "model_head.rknn"))

tracking = False
with vg.Camera(640, 360, "bgr") as camera, vg.GUI.screen(fps=30) as ui:
    while True:
        image = camera.snapshot_latest()
        with ui.frame(title="目标跟踪" if tracking else "拖框选择目标",
                      action="重选" if tracking else "退出", page="track"):
            if ui.action:
                if not tracking:
                    break
                tracking = False
            if tracking:
                result = tracker.track(image)
                image.draw_rectangle(result.box, color=(0, 255, 0), thickness=2)
                image.draw_string(8, 24, f"{result.score:.2f}", color=(255, 255, 0))
                ui.image(image, rect=(0, 44, 320, 196))
            else:
                box = ui.image(image, select="roi", min_size=12, rect=(0, 44, 320, 196))
                if box is not None and min(box[2:]) >= 12:
                    tracker.init(image, box)
                    tracking = True
