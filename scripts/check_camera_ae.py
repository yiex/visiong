# SPDX-License-Identifier: LGPL-3.0-or-later
"""Observe linear AE decisions, frame cadence and V4L2 controls on one stream.
There is no pass criterion on brightness, gain, or direction of AE changes.
"""
import json
import math
import signal

import visiong as vg
from bench_camera_isp import sensor_controls


def run():
    cam = vg.Camera(640, 480, 'yuv', isp_path='main')
    try:
        for fps in (60, 0, 45, 30, 60):
            cam.set_frame_rate(fps)
            cam.skip(32)
            start = cam.capture_info()
            for _ in range(32):
                cam.snapshot()
            end = cam.capture_info()
            ae = cam.get_exposure_info()
            measured = 32e6 / (end['timestamp_us'] - start['timestamp_us'])
            controls = sensor_controls()
            print('DATA AE', json.dumps(dict(request=fps, actual=round(measured, 3),
                  rolling=round(end['capture_fps'], 3), v4l2=controls, ae=ae)), flush=True)
            assert end['dequeued'] - start['dequeued'] == 32
            assert start['sequence_gaps'] == end['sequence_gaps']
            assert end['damaged'] == end['requeue_errors'] == 0
            assert cam.get_exposure_mode() == 'auto'
            assert 0 < ae['time_s'] <= .2 and ae['analog_gain'] > 0
            assert all(math.isfinite(v) for v in ae.values())
            assert 0 < end['capture_fps'] < 62
            if fps:
                assert abs(measured / fps - 1) < .035
                assert abs(end['capture_fps'] / fps - 1) < .035
        for value in (float('nan'), float('inf'), -1., 0.):
            try:
                cam.set_exposure_time(value)
            except ValueError:
                continue
            raise AssertionError('invalid time accepted')
    finally:
        cam.release()
    try:
        cam.get_exposure_info()
    except RuntimeError:
        pass
    else:
        raise AssertionError('queried AE on a closed stream')
    print('PASS AE reporting, fixed/auto cadence transitions and shutdown')


if __name__ == '__main__':
    signal.alarm(45)
    run()
