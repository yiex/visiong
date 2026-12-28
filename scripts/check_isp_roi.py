# SPDX-License-Identifier: LGPL-3.0-or-later
"""Test exact path windows on the RV1106, without storing images or grading brightness."""

import os
import signal

import numpy as np
import visiong as vg

from bench_camera_isp import rga_count


def compare(cam, region, expected, fmt, scale):
    """Match one output with a slice of the other output on the very same exposure."""
    x, y, w, h = (v // scale for v in expected)
    cam.sub(w, h, fmt, isp_path='self', isp_roi=region)
    try:
        info = cam.sub_capture_info()
        assert info['crop_backend'] == 'isp' and tuple(info['crop']) == expected, info
        assert tuple(cam.capture_info()['crop']) == (0, 0, 1920, 1080)
        cam.skip(16)
        irq = rga_count()
        metrics = []
        for i in range(36):
            a, b = cam.snapshots_sync(latest=True, max_drop=16)
            ia, ib = cam.capture_info(), cam.sub_capture_info()
            assert ia['timestamp_us'] == ib['timestamp_us'] and ia['sequence'] == ib['sequence']
            if i % 6 == 0:
                frame = a.luma_view()
                ref = frame[y:y+h, x:x+w][8:-8:5, 8:-8:5].astype(np.int16)
                dst = b.luma_view()
                assert dst.shape == (h, w), dst.shape
                zero = float(np.abs(ref - dst[8:-8:5, 8:-8:5]).mean())
                dx = float(np.abs(ref - dst[8:-8:5, 10:-6:5]).mean())
                dy = float(np.abs(ref - dst[10:-6:5, 8:-8:5]).mean())
                metrics.append((zero, dx, dy))
                if fmt == 'yuv':
                    src_uv = a.yuv_planes()[1][y//2:(y+h)//2, x//2:(x+w)//2]
                    dst_uv = b.yuv_planes()[1]
                    assert dst_uv.shape == src_uv.shape
                    chroma = np.abs(src_uv[4:-4:3, 4:-4:3].astype(np.int16) - dst_uv[4:-4:3, 4:-4:3])
                    assert chroma.mean() < 2.0, float(chroma.mean())
                    del src_uv, dst_uv, chroma
                del frame, dst, ref
            del a, b
        events = rga_count() - irq
        aligned, dx, dy = ((values[2] + values[3]) / 2.0 for values in map(sorted, zip(*metrics)))
        print('DATA ROI', fmt, scale, region, expected, 'median aligned, dx, dy',
              tuple(round(float(x), 4) for x in (aligned, dx, dy)), 'irq', events, flush=True)
        # Do not demand detail, a particular color or brightness. A scene with
        # structure should agree better than the two-pixel negative controls.
        assert aligned < 2.0
        if min(dx, dy) > 1.0:
            assert aligned < min(dx, dy)
        assert events == 0
        assert ia['damaged'] == ib['damaged'] == 0
        assert ia['cpu_copies'] == ib['cpu_copies'] == 0
    finally:
        cam.close_sub()


def check_rejection():
    for roi in ((-2, 0, 320, 240), (160, 75, 640, 480), (0, 0, 240, 240), (0, 2, 321, 240),
                (0, 0, 320, 0), (1602, 0, 320, 240), (1600, 842, 320, 240),
                (2147483646, 0, 320, 240)):
        try:
            cam = vg.Camera(320, 240, isp_roi=roi)
        except (ValueError, RuntimeError):
            continue
        cam.release()
        raise AssertionError(roi)
    key = 'VISIONG_ISP_CROP'
    saved = os.environ.get(key)
    try:
        os.environ[key] = '0'
        cam = vg.Camera()
        assert not cam.init(320, 240, isp_roi=(60, 60, 640, 480))
        assert not cam.is_initialized()
    finally:
        if saved is None:
            del os.environ[key]
        else:
            os.environ[key] = saved
    print('PASS invalid, out of bounds and disabled ISP regions rejected')


def run():
    check_rejection()
    for scale in (1, 2):
        with vg.Camera(1920//scale, 1080//scale, 'yuv', isp_path='main', sensor_mode='full') as cam:
            for region, expected, fmt in [
                    ((0, 0, 640, 480), (0, 0, 640, 480), 'yuv'),
                    ((1280, 600, 640, 480), (1280, 600, 640, 480), 'gray'),
                    ((80, 240, 800, 480), (160, 240, 640, 480), 'yuv'),
                    ((864, 96, 640, 720), (864, 216, 640, 480), 'gray'),
                    ((336, 216, 640, 360), (336, 216, 640, 360), 'yuv')]:
                compare(cam, region, expected, fmt, scale)
            with cam.open_stream(320, 240, 'gray', isp_roi=(800, 480, 640, 480)) as aux:
                aux.skip(8)
                assert tuple(aux.capture_info()['crop']) == (800, 480, 640, 480)
            cam.sub(320, 240)
            assert tuple(cam.sub_capture_info()['crop']) == (240, 0, 1440, 1080)
    with vg.Camera(320, 240, 'nv21', sensor_mode='auto', isp_roi=(1280, 600, 640, 480)) as cam:
        cam.skip(12)
        info = cam.capture_info()
        assert info['sensor_mode'] == 'full' and tuple(info['crop']) == (1280, 600, 640, 480)
        assert cam.snapshot().luma_view().shape == (240, 320)
    with vg.Camera(640, 360, isp_path='self', sensor_mode='full') as cam:
        cam.skip(8)
        assert tuple(cam.capture_info()['crop']) == (0, 0, 1920, 1080)
    print('PASS synchronized off-center regions, scaling, branch isolation and restoration')


if __name__ == '__main__':
    signal.alarm(75)
    run()
