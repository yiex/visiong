# SPDX-License-Identifier: LGPL-3.0-or-later
"""识别已裁好的车牌。用 VigIDE 素材输入发送单张车牌或一段近景视频。"""
import os

import visiong as vg

root = os.getenv("VISIONG_MODEL_DIR", "model")
model = vg.NPU("lprnet", os.path.join(root, "lprnet", "lprnet.rknn"))

with vg.Media(format="bgr") as source, vg.Display() as display:
    for plate in source:
        text = model.recognize_plate(plate)
        print(source.index, source.timestamp_ms, text)
        display.display(plate)
