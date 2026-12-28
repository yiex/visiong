# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deterministic clipped overlays and GUI copy-on-write checks. No screen required."""
import hashlib
import visiong as vg


def overlays(dma):
    raw = bytes([40]) * (318*162) + bytes([128]) * (318*81)
    image = vg.ImageBuffer.from_bytes(raw, 318, 162, 'nv12')
    if dma:
        image = image.to_dma()
    digest = hashlib.sha256()
    for i in range(108):
        label = 'Score 0.94' if i % 4 else 'Test-' + str(i)
        image.draw_string(i*43 % 380-46, i*59 % 215-27, label, scale=(.6, .83, 1.2)[i%3],
                          color=((i*33)%255, (i*55)%255, 155), thickness=1 + i%2)
        digest.update(image.data)
    print('PASS overlays', dma, digest.hexdigest())
    return digest.hexdigest()


reference = "491d88931501c3fdca96038cb924241b9a76863490f13716713b6de8435bf960"
assert overlays(True) == overlays(False) == reference

gui = vg.GUI(320, 240)
for shared in (True, False):
    image = vg.ImageBuffer.create(320, 240, 'bgr', (32, 255, 32))
    if shared:
        original = image.data
        view = image.numpy_view()
    with gui.frame(image, [], overlay=True):
        gui.button("VG", primary=True, rect=(10, 10, 92, 44))
    if shared:
        assert view.tobytes() == original
        assert image.data != original
    else:
        assert image.is_dma
    print("PASS GUI shared", shared)

canvas = vg.ImageBuffer.create(320, 240, "bgr")
saved = canvas.data
pinned = canvas.numpy_view()
src = vg.ImageBuffer.create(160, 160, "bgr", (245, 180, 25))
canvas.paste(src, 7, 15)
assert saved == pinned.tobytes() and canvas.data != saved
print('PASS paste detaches shared view')
