# SPDX-License-Identifier: LGPL-3.0-or-later
"""GC2093 linear reference at fixed shutter and gain, on a stationary target.

Use under constant, flicker-free lighting. Pass a driver-supported sensor mode
as the argument for a comparison run. An actual binned candidate must also be
verified against the original full field and RAW data. Processed Y values alone
cannot establish photon sensitivity. No images are saved.
"""
import signal
import sys

import numpy as np
import visiong as vg
from bench_camera_isp import rga_count, sensor_controls


def measure(w, h, policy):
    with vg.Camera(w, h, sensor_mode=policy) as c:
        c.set_exposure_mode("manual")
        c.set_exposure_time(.004)
        c.set_exposure_gain(2)
        c.skip(40)
        start = c.capture_info()
        irq = rga_count()
        for _ in range(120):
            c.snapshot()
        end = c.capture_info()
        delta = rga_count() - irq
        frames = end['sequence'] - start['sequence']
        fps = frames * 1e6 / (end['timestamp_us'] - start['timestamp_us'])
        assert frames == 120 and not end['damaged'] and delta == 0
        samples = []
        for _ in range(24):
            frame = c.snapshot()
            samples.append(frame.luma_view()[::12, ::12].copy())
            del frame
        y = np.array(samples, np.float32)
        valid = (y.min(axis=0) > 8) & (y.max(axis=0) < 247)
        noise = float(y.std(axis=0)[valid].mean()) if valid.any() else None
        print("DATA", w, h, policy, end['sensor_mode'], end['sensor_width'], end['sensor_height'],
              end['crop'], "fps", round(fps, 2), "RGA", delta,
              "exposure_ms", round(c.get_exposure_time()*1000, 3), "gain", c.get_exposure_gain(),
              "controls", sensor_controls(), "Y", round(float(y.mean()), 2),
              "temporal_std", None if noise is None else round(noise, 2),
              "usable", round(float(valid.mean()), 2), flush=True)


if __name__ == '__main__':
    signal.alarm(50)
    for size in ((960, 540), (640, 360), (320, 240)):
        measure(*size, sys.argv[1] if len(sys.argv) > 1 else 'auto')
    print('PASS GC2093 fixed-exposure reference')
