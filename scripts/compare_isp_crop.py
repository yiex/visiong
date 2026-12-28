# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare legacy and direct ISP crops on the same exposures. Do not save images.

Run on the RV1106 with the VisionG 1.3.1 build. The two output paths share
one sensor and AE. No scene brightness, contrast or similarity threshold is
used. Values include resampling and changed field of view, not just noise.
"""

import json
import math
import os
import signal

import numpy as np
import visiong as vg


def sample(frame):
    # Use a grid and its right/bottom neighbors to measure local contrast.
    # Avoid full-frame float arrays on the 128 MiB board.
    y, uv = frame.yuv_planes()
    x = y[8:-8:6, 8:-8:6].astype(np.float32)
    edge = (float(np.abs(x - y[8:-8:6, 9:-7:6]).mean()) +
            float(np.abs(x - y[9:-7:6, 8:-8:6]).mean())) / 2
    return x, uv[4:-4:3, 4:-4:3].astype(np.int16), edge


def metrics(a, b):
    x, u, e0 = sample(a)
    y, v, e1 = sample(b)
    return [float(t) for t in (np.abs(x - y).mean(), (y - x).mean(), np.abs(u - v).mean(),
                               e0, e1, x.mean(), y.mean(), x.std(), y.std())]


def median(values):
    # The minimal NumPy shipped with 0.7 does not have np.median.
    row = sorted(values)
    return (row[(len(row) - 1) // 2] + row[len(row) // 2]) * 0.5


def compare(width, height, policy, rounds=12):
    # Each stream reads its own crop preference on open.
    os.environ['VISIONG_ISP_CROP'] = '0'
    with vg.Camera(width, height, 'yuv', isp_path='main', sensor_mode='full') as cam:
        os.environ['VISIONG_ISP_CROP'] = 'required'
        cam.sub(width, height, 'yuv', crop_mode=policy, isp_path='self')
        cam.skip(36)
        ref = cam.capture_info()
        alt = cam.sub_capture_info()
        assert ref['crop_backend'] == 'post' and alt['crop_backend'] == 'isp', (ref, alt)
        assert ref['yuv_range'] == alt['yuv_range'] == 'full'
        rows = []
        for _ in range(rounds):
            a, b = cam.snapshots_sync(latest=True, max_drop=24)
            x, y = cam.capture_info(), cam.sub_capture_info()
            assert x['timestamp_us'] == y['timestamp_us'] and x['sequence'] == y['sequence']
            assert x['damaged'] == y['damaged'] == x['requeue_errors'] == y['requeue_errors'] == 0
            rows.append(metrics(a, b))
            del a, b
        ae = cam.get_exposure_info()
        keys = ('mae_y', 'bias_y', 'mae_uv', 'edge_post', 'edge_isp',
                'y_post', 'y_isp', 'std_post', 'std_isp')
        med = {k: round(median(values), 4) for k, values in zip(keys, zip(*rows))}
        assert all(math.isfinite(t) for row in rows for t in row)
        data = dict(output=[width, height], policy=policy, pairs=rounds,
                    post_canvas=[cam.actual_width, cam.actual_height], isp_window=alt['crop'],
                    ae_limit=bool(ae['at_limit']), exposure_ms=round(ae['time_s'] * 1000, 3),
                    gain=round(ae['analog_gain'], 2), **med)
        print('RESULT', json.dumps(data, separators=(',', ':')), flush=True)
        return rounds


def main():
    original = os.environ.get('VISIONG_ISP_CROP')
    signal.alarm(75)
    try:
        total = 0
        for width, height in [(960, 720), (720, 720), (640, 480), (640, 640), (320, 240), (224, 224)]:
            total += compare(width, height, 'auto')
            if height != 720:
                total += compare(width, height, '16:9')
        print('PASS', total, 'synchronized legacy RGA and direct ISP pairs, no brightness threshold')
    finally:
        if original is None:
            os.environ.pop('VISIONG_ISP_CROP', None)
        else:
            os.environ['VISIONG_ISP_CROP'] = original
        signal.alarm(0)


if __name__ == '__main__':
    main()
