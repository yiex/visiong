# SPDX-License-Identifier: LGPL-3.0-or-later
import visiong as vg

camera = vg.Camera(640, 480, "yuv")
display = vg.DisplayUSB(jpeg_quality=75)

while True:
    img = camera.snapshot()
    display.display(img)
