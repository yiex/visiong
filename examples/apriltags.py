# SPDX-License-Identifier: LGPL-3.0-or-later
"""定位 tag36h11 标记并叠加编号和中心十字。"""
import visiong as vg

with vg.Camera(640, 480, "yuv") as camera, vg.Display(latest=True) as display:
    while True:
        image = camera.snapshot_latest()
        for tag in image.luma().find_apriltags(family="tag36h11"):
            x, y = round(tag.cx), round(tag.cy)
            image.draw_cross(x, y, color=(0, 255, 0))
            image.draw_string(x + 8, y, str(tag.id), color=(255, 255, 0), thickness=2)
        display.display(image)
