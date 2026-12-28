# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare two ISP outputs from the same exposure on the board. Never write frames."""

import numpy as np
import visiong as vg


def pair(cam, aux):
    a = cam.snapshot()
    b = aux.snapshot()
    for _ in range(12):
        ca, cb = cam.capture_info(), aux.capture_info()
        delta = ca['timestamp_us'] - cb['timestamp_us']
        if abs(delta) < 4000 and ca['sequence'] == cb['sequence']:
            return a, b, ca, cb
        if delta < 0:
            a = cam.snapshot()
        else:
            b = aux.snapshot()
    raise RuntimeError('Unmatched ISP frames: %s vs %s' % (ca, cb))


def measure(outer_width, inner_width, height, fmt):
    # Use equal scale in both paths. For example, 1280x720 and 960x720
    # downscale by 3/2 and differ only by their center crop.
    camera = vg.Camera(outer_width, height, 'yuv', False, 'off', 'main', sensor_mode='full')
    aux = camera.open_stream(inner_width, height, fmt, 'auto', 'self')
    try:
        for i in range(48):
            a, b, ca, cb = pair(camera, aux)
            del a, b
        print('PROBE', ca, cb, flush=True)
        assert ca['crop_backend'] == 'none' and cb['crop_backend'] == 'isp'
        offset = (outer_width - inner_width) // 2
        for trial in range(3):
            a, b, ca, cb = pair(camera, aux)
            raw0 = a.data
            raw1 = b.data
            del a, b
            full = np.frombuffer(raw0, dtype=np.uint8, count=height*outer_width).reshape(height, outer_width)
            patch = np.frombuffer(raw1, dtype=np.uint8, count=height*inner_width).reshape(height, inner_width)
            # Compute errors on a grid, including positive and negative controls.
            ref = patch[8:-8:7, 8:-8:7].astype(np.int16)
            def error(x, y):
                view = full[8+y:height-8+y:7, offset+x+8:offset+x+inner_width-8:7]
                return round(float(np.abs(view - ref).mean()), 3)
            errs = {shift:error(*shift) for shift in [(0,0),(-2,0),(2,0),(-48,0),(48,0),(0,-6),(0,6)]}
            print('RESULT', 'pair', outer_width, inner_width, height, fmt, ca['sequence'],
                  ca['timestamp_us']-cb['timestamp_us'], errs, flush=True)
            # With sufficient scene variance, a correct center should be
            # closer than the deliberately shifted alternatives.
            if ref.std() > 0.75:
                assert errs[(0, 0)] < min(errs[(-48, 0)], errs[(48, 0)]), errs
            if trial == 0:
                print(open('/proc/rkisp-vir0').read().split('MIR_FLIP')[0])
            # Let both V4L2 queues settle following CPU diagnostics.
            for _ in range(8):
                a,b,_,_ = pair(camera,aux)
                del a,b
    finally:
        aux.release()
        camera.release()


if __name__ == '__main__':
    for args in [(1280, 960, 720, 'yuv'), (1280, 720, 720, 'gray')]:
        measure(*args)
