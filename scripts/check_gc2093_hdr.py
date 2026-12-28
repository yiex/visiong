# SPDX-License-Identifier: LGPL-3.0-or-later
"""GC2093 on RV1106. Keep a textured, asymmetric scene still. No frames saved."""
import fcntl
import glob
import signal
import struct

import numpy as np
import visiong as vg
from bench_camera_isp import rga_count


def hdr_mode():
    for name in glob.glob('/sys/class/video4linux/v4l-subdev*/name'):
        with open(name) as node:
            if '_gc2093 ' not in node.read():
                continue
        with open('/dev/' + name.split('/')[-2], 'rb+', buffering=0) as device:
            # RV1106 RKMODULE_GET_HDR_CFG, first field is rkmodule_hdr_mode.
            return struct.unpack_from('I', fcntl.ioctl(device, 0x808856c4, bytes(136)))[0]
    raise RuntimeError('GC2093 subdevice missing')


def check(hdr, side, sub):
    with vg.Camera(side, side, 'yuv', hdr=hdr, sub_size=sub) as c:
        c.set_flip(1, 1)
        c.sub(*sub, 'gray')
        c.skip(24)
        try:
            c.sub(0, 320, 'gray')
        except ValueError:
            assert c.has_sub()
        else:
            raise AssertionError('Invalid secondary accepted')
        assert hdr_mode() == (5 if hdr else 0)
        before = rga_count()
        uncertain = 0
        baseline = None
        for f, m in [(0, 0), (1, 1), (1, 0), (0, 1), (0, 0)]:
            c.set_flip(f, m)
            c.skip(3)
            images = []
            for _ in range(4):
                pair = c.snapshots_sync(latest=True, max_drop=20)
                info = c.capture_info(), c.sub_capture_info()
                assert info[0]['timestamp_us'] == info[1]['timestamp_us']
                assert info[0]['sequence'] == info[1]['sequence']
                assert [(im.width, im.height) for im in pair] == [(side, side), sub]
                for row in info:
                    assert row['flip_backend'] == 'isp' and (row['flip'], row['mirror']) == (f, m)
                    assert row['hdr'] == hdr and not row['damaged']
                    if hdr:
                        assert row['sensor_mode'] == 'full'
                if info[0]['sensor_mode'] == 'full':
                    assert tuple(info[0]['crop']) == (420, 0, 1080, 1080)
                images.append([im.luma_view().astype(np.float32) for im in pair])
                del pair
            mean = [sum(frames) / len(images) for frames in zip(*images)]
            if baseline is None:
                baseline = mean
                continue
            for ref, frame in zip(baseline, mean):
                errors = [float(np.abs(ref - frame[::y, ::x]).mean())
                          for y in (1, -1) for x in (1, -1)]
                best, second = sorted(errors)[:2]
                if second - best < max(1.0, best * .25):
                    uncertain += 1
                else:
                    assert errors[2*f+m] == best, (side, sub, hdr, f, m, errors)
        assert rga_count() == before
        print('TEST square', side, sub, 'HDR', hdr, info[0]['sensor_mode'],
              'uncertain orientations', uncertain, 'of 8', flush=True)


if __name__ == '__main__':
    signal.alarm(90)
    for enabled in (False, True, False):
        for size, secondary in [(320, (320, 180)), (480, (320, 240)), (640, (320, 320))]:
            check(enabled, size, secondary)
    print('PASS square geometry, sync, HDR readback, ISP flip and RGA counters')
