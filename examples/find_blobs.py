# SPDX-License-Identifier: LGPL-3.0-or-later
"""用 HSV 阈值找蓝色物体，在最大的色块上标出中心点。"""
import visiong as vg

BLUE = [(100, 130, 100, 255, 50, 255)]

with vg.Camera(640, 360, "bgr") as camera, vg.Display(latest=True) as display:
    while True:
        image = camera.snapshot_latest()
        blobs = image.find_blobs(BLUE, area_threshold=150, pixels_threshold=150)
        if blobs:
            target = max(blobs, key=lambda blob: blob.pixels)
            image.draw_rectangle(target.rect, color=(0, 255, 0), thickness=2)
            image.draw_cross(target.cx, target.cy, color=(255, 255, 255))
        display.display(image)
