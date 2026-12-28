# SPDX-License-Identifier: LGPL-3.0-or-later
"""用固定灰度图验证亮点定位，不需要相机、模型或显示设备。"""
import visiong as vg

width, height = 160, 120
pixels = bytearray(width * height)
for y in range(30, 70):
    start = y * width + 50
    pixels[start:start + 24] = b"\xff" * 24

image = vg.ImageBuffer.from_bytes(pixels, width, height, "gray")
blobs = image.find_blobs([(200, 255)], x_stride=1, y_stride=1)
assert len(blobs) == 1 and blobs[0].rect == (50, 30, 24, 40)
blob = blobs[0]
print("rect", blob.rect, "center", (blob.cx, blob.cy), "pixels", blob.pixels)
