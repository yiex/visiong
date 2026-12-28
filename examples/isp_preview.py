# SPDX-License-Identifier: LGPL-3.0-or-later
"""VigIDE, USB. Use the normal Run and Stop buttons. No model or network."""
import visiong as vg

if not hasattr(vg.Camera, "get_exposure_info"):
    raise RuntimeError("This example needs the VisionG 1.3.1 RV1106 build.")

with vg.Camera(640, 480, "yuv") as camera:
    display = vg.DisplayUSB(jpeg_quality=75)
    try:
        camera.skip(20)
        count = 0
        while True:
            frame = camera.snapshot_latest()
            if not display.submit(frame):
                raise RuntimeError("USB preview is unavailable")
            count += 1
            if count % 120 == 0:
                info = camera.capture_info()
                ae = camera.get_exposure_info()
                print("ISP", info["crop_backend"], info["crop"], "mode", info["sensor_mode"],
                      "fps", round(info["capture_fps"], 2),
                      "copies", info["cpu_copies"],
                      "exposure_ms", round(ae["time_s"] * 1000, 2),
                      "gain", round(ae["analog_gain"], 2),
                      "AE_limit", ae["at_limit"], flush=True)
    finally:
        display.close()
