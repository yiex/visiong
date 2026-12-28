# SPDX-License-Identifier: LGPL-3.0-or-later
"""Record a short, synthetic pattern for independent host decoding.
Run with the name of a fresh output directory. No camera is used.
"""
import os
import signal
import sys
import visiong as vg


def record(folder):
    os.mkdir(folder)
    w, h = 640, 480
    # Separate alternating frames by >100 luma units to detect repeats and shifts.
    base = [vg.ImageBuffer.from_bytes(bytes([v]) * (800*600) + bytes([128]) * (800*300),
                                    800, 600, "nv12") for v in (32, 200)]
    frames = [g.resize(w, h) for g in base]
    assert all("zero-copy" in str(img) for img in frames)
    frames[1].save_mpp_jpg(folder + "/bright.jpg", 85)
    for codec in ("h264", "h265"):
        out = vg.MppRecorder(folder + "/" + codec + ".mp4", codec, fps=30)
        try:
            for i in range(30):
                out.write(frames[i & 1])
                assert out.is_open()
        finally:
            out.close()
    print("PASS closed JPEG and two MP4 recordings")


if __name__ == "__main__":
    signal.alarm(40)
    record(sys.argv[1])
    signal.alarm(0)
