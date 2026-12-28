# SPDX-License-Identifier: LGPL-3.0-or-later
"""Square HDR preview with a synchronized 16:9 gray stream. Stop with VigIDE."""
import visiong as vg

print(vg.Camera.sensor_modes(), flush=True)
with vg.Camera(640, 640, "yuv", hdr=True, sub_size=(320, 180)) as camera:
    camera.sub(320, 180, "gray")
    camera.set_flip(1, 1)
    camera.skip(20)
    display = vg.DisplayUSB(jpeg_quality=75)
    try:
        count = 0
        while True:
            frame, aux = camera.snapshots_sync(latest=True, max_drop=16)
            if not display.submit(frame):
                raise RuntimeError("USB preview is unavailable")
            count += 1
            if count % 60 == 0:
                info = camera.capture_info()
                print("HDR", info["hdr"], info["sensor_mode"], info["flip_backend"],
                      info["crop"], "aux", aux.width, aux.height,
                      "fps", round(info["capture_fps"], 2), flush=True)
    finally:
        display.close()
