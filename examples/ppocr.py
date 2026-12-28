# SPDX-License-Identifier: LGPL-3.0-or-later
"""检测并识别文字，使用中文字体将结果绘制到预览画面。"""
import os

import visiong as vg

folder = os.path.join(os.getenv("VISIONG_MODEL_DIR", "model"), "ppocr")
ocr = vg.PPOCR(det_model_path=os.path.join(folder, "ppocrv3_det.rknn"),
               rec_model_path=os.path.join(folder, "ppocrv4_rec.rknn"),
               dict_path=os.path.join(folder, "ppocr_keys_v1.txt"))
vg.ImageBuffer.set_text_font(os.path.join(folder, "heiti_ppocr.ttf"))
try:
    with vg.Camera(640, 360, "bgr") as camera, vg.Display(latest=True) as display:
        while True:
            image = camera.snapshot_latest()
            for item in ocr.infer(image):
                x, y, w, h = item.rect
                image.draw_rectangle((x, y, w, h), color=(0, 255, 0), thickness=2)
                image.draw_string(x, max(0, y - 24), item.text, color=(255, 255, 0))
            display.display(image)
finally:
    vg.ImageBuffer.clear_text_font()
