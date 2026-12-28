# SPDX-License-Identifier: LGPL-3.0-or-later
"""从 VigIDE 接收图片或视频，按素材时间输出亮区位置。"""
import visiong as vg

with vg.Media(format="yuv") as source, vg.Display() as display:
    for image in source:
        gray = image.luma()
        blobs = gray.find_blobs([(215, 255)], pixels_threshold=80)
        target = max(blobs, key=lambda blob: blob.pixels, default=None)
        if target is not None:
            image.draw_rectangle(target.rect, color=(0, 255, 0), thickness=2)
        print(source.index, source.timestamp_ms, target.rect if target else None)
        display.display(image)
