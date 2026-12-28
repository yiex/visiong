# SPDX-License-Identifier: LGPL-3.0-or-later
"""预览二维码边界。相同内容持续可见时只输出一次。"""
import visiong as vg

previous = set()
with vg.Camera(640, 480, "yuv") as camera, vg.Display(latest=True) as display:
    while True:
        image = camera.snapshot_latest()
        visible = set()
        for code in image.luma().find_qrcodes():
            points = code.corners
            for i, (x, y) in enumerate(points):
                x0, y0 = points[i - 1]
                image.draw_line(x0, y0, x, y, color=(0, 255, 0), thickness=2)
            visible.add(code.payload)
        for payload in sorted(visible - previous):
            print(repr(payload.decode("utf-8", errors="replace")))
        previous = visible
        display.display(image)
