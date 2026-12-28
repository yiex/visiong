# SPDX-License-Identifier: LGPL-3.0-or-later
"""固定机位比较画面相似度。可在 templates 目录放置参考图。"""
import os

import visiong as vg

WIDTH, HEIGHT = 320, 240
templates = []
names = []
if os.path.isdir("templates"):
    for name in sorted(os.listdir("templates")):
        path = os.path.join("templates", name)
        if not os.path.isfile(path) or not name.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        reference = vg.ImageBuffer.load(path).to_grayscale()
        if (reference.width, reference.height) != (WIDTH, HEIGHT):
            reference = reference.resize(WIDTH, HEIGHT)
        templates.append(reference.to_dma())
        names.append(name)
        if len(templates) == 8:
            break

ive = vg.IVE()
with vg.Camera(WIDTH, HEIGHT, "yuv") as camera, vg.Display(latest=True) as display:
    if not templates:
        camera.skip(15)
        templates.append(camera.snapshot_latest().luma().copy())
        names.append("Start")
    for index, name in enumerate(names, 1):
        print(index, name)
    while True:
        image = camera.snapshot_latest()
        scores = ive.ncc_many(image.luma(), templates)
        best = max(range(len(scores)), key=scores.__getitem__)
        image.draw_string(8, 24, f"#{best + 1}  NCC {scores[best]:.3f}", color=(0, 255, 0))
        display.display(image)
