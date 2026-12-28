# SPDX-License-Identifier: LGPL-3.0-or-later
"""On-target GC2093 sensor and cadence tests. No frames are written.

Pass --window on boards built with the multi-window driver and all four matched IQ files.
"""
import signal
import sys
import time

import visiong as vg


def cadence(camera, fps, samples=60):
    camera.set_frame_rate(fps)
    camera.skip(20)
    stamps = []
    sequences = []
    start = time.monotonic()
    for _ in range(samples):
        camera.snapshot()
        info = camera.capture_info()
        stamps.append(info["timestamp_us"])
        sequences.append(info["sequence"])
    delivered = samples / (time.monotonic() - start)
    assert all(b > a for a, b in zip(stamps, stamps[1:])), stamps
    assert all(b > a for a, b in zip(sequences, sequences[1:])), sequences
    measured = 1e6 * (len(stamps) - 1) / (stamps[-1] - stamps[0])
    lost = sequences[-1] - sequences[0] - len(sequences) + 1
    print("TEST cadence", info["sensor_mode"], fps, round(measured, 2), round(delivered, 2),
          "gaps", lost, "exposure_ms", round(camera.get_exposure_time() * 1e3, 3))
    assert abs(measured / fps - 1) < 0.035 and lost == 0
    assert abs(delivered / fps - 1) < 0.06


def run():
    window = "--window" in sys.argv[1:]
    c = vg.Camera()
    try:
        c.init(320, 240, sensor_mode="unsupported")
        raise AssertionError("Unknown sensor mode accepted")
    except ValueError:
        pass
    modes = vg.Camera.sensor_modes()
    print('TEST available', modes, flush=True)
    full = ("full", 1920, 1080, 60)
    plans = [("480p126", 640, 480, 126), ("540p120", 960, 540, 120), ("720p90", 1280, 720, 90),
             ("640x640p105", 640, 640, 105)]
    for mode, w, h, rate in plans:
        try:
            vg.Camera(320, 240, hdr=True, sensor_mode=mode)
        except ValueError:
            pass
        else:
            raise AssertionError("Window accepted in HDR")
        if window:
            assert any((m["sensor_mode"], m["width"], m["height"], m["fps"]) ==
                       (mode, w, h, rate) and m["iq_ready"] for m in modes)
        elif not any(m["sensor_mode"] == mode and m["iq_ready"] for m in modes):
            try:
                vg.Camera(320, 240, sensor_mode=mode)
            except RuntimeError:
                print("PASS", mode, "unavailable, strict request rejected")
            else:
                raise AssertionError("Unexpected window mode")
    # A request for fewer output pixels must not change the sensor field.
    cases = [(640, 480, "full", None, full), (640, 360, None, None, full),
             (320, 180, "auto", None, full), (960, 540, None, None, full),
             (1280, 720, None, None, full), (320, 240, None, None, full),
             (640, 640, "auto", (320, 180), full), (320, 240, "window", None, plans[0]),
             (640, 360, "window", None, plans[1]), (640, 360, "auto", None, full),
             (640, 480, "window", None, plans[1]), (640, 640, "window", None, plans[3]),
             (320, 320, "window", (320, 180), plans[3]), (480, 480, "window", (320, 240), plans[3]),
             (320, 240, "window", (1280, 720), plans[2]), (1440, 810, "window", None, full)]
    if window:
        cases.extend((w, h, name, None, (name, w, h, fps)) for name, w, h, fps in reversed(plans))
        cases.append((1280, 720, "full", None, full))
    for w, h, policy, sub, expected in cases:
        options = {} if policy is None else {"sensor_mode": policy}
        assert c.init(w, h, sub_size=sub, **options)
        try:
            info = c.capture_info()
            if not window:
                expected = full
            assert tuple(info[k] for k in ("sensor_mode", "sensor_width", "sensor_height",
                                           "sensor_max_fps")) == expected, info
            if w * 9 == h * 16 and expected == full:
                assert tuple(info["crop"]) == (0, 0, 1920, 1080), info
            print("TEST negotiated", w, h, policy, expected, "crop", info["crop"], flush=True)
            try:
                c.set_frame_rate(expected[-1] + 1)
                raise AssertionError("Unsupported rate accepted")
            except ValueError:
                pass
            for fps in ([30, 45, 60] if policy == "full" else
                        [60, expected[-1]] if expected[-1] > 60 else [60]):
                cadence(c, fps, 40)
            if sub or expected != full:
                c.sub(*(sub or (320, 240)), "gray")
                c.skip(12)
                for _ in range(24):
                    main, aux = c.snapshots_sync(latest=True)
                    assert c.sub_capture_info()["sensor_mode"] == expected[0]
                    assert c.sub_capture_info()["timestamp_us"] == c.capture_info()["timestamp_us"]
                    del main, aux
                c.close_sub()
                assert abs(c.capture_info()["capture_fps"] / expected[-1] - 1) < .05
        finally:
            c.release()
    with vg.Camera(640, 360, sensor_mode="window", hdr=True) as hdr:
        assert hdr.capture_info()["sensor_mode"] == "full"
    print("PASS GC2093 mode selection and frame timestamp checks")


if __name__ == "__main__":
    signal.alarm(150)
    run()
