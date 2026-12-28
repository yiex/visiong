# SPDX-License-Identifier: LGPL-3.0-or-later
"""VigIDE 素材输入。选择图片或视频，在板上做姿态推理。"""
import visiong as vg

model = vg.NPU("yolo11_pose", "model/yolo11/pose/yolo11n-pose_320.rknn", box=0.35)

with vg.Media() as source, vg.Display() as screen:
    for frame in source:
        people = model.infer(frame, draw=True)
        screen.display(frame)
        if source.index % 30 == 0:
            print(source.index, source.timestamp_ms, len(people))
