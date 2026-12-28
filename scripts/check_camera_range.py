# SPDX-License-Identifier: LGPL-3.0-or-later
"""RV1106 full-range verification. Only artificial swatches are encoded to a temporary file."""

import os
import signal

import numpy as np
import visiong as vg

from bench_camera_isp import rga_count
from check_camera_mpp import encode, sender


def encode_decode(image):
    stream = sender(True)
    try:
        packet = encode(stream, image)
        path = '/tmp/vg-swatch-%d.jpg' % os.getpid()
        with open(path, 'xb') as dst:
            try:
                dst.write(packet)
                dst.flush()
                return vg.ImageBuffer.load(path).to_format('rgb').data
            finally:
                os.unlink(path)
    finally:
        stream[0].close()
        stream[1].close()
        os.environ.pop('VISIONG_MPP_DMA', None)


def check_samples():
    y = bytes(range(256)) * 96
    packed = y + b'\x80' * (256 * 48)
    reference = bytes(v for i in range(256) for v in (i, i, i)) * 96
    for fmt in ('nv12', 'nv21'):
        image = vg.ImageBuffer.from_bytes(packed, 256, 96, fmt)
        legacy = image.to_format('bgr').data
        assert image.yuv_range == 'limited' and legacy[16*3:16*3+3] == b'\0\0\0'
        cached = image.numpy_view()
        image.set_yuv_range('full')
        assert image.data == packed and image.numpy_view().tobytes() == reference
        assert cached.tobytes() == legacy
        dma = image.to_dma()
        for sample in (image, dma, dma.copy(), dma.resize(256, 96), dma.crop((0, 0, 256, 96))):
            assert sample.yuv_range == 'full'
            assert sample.to_format('rgb').data == reference
        assert dma.transform(256, 96, 'bgr', fast=True).data == reference
        assert dma.luma().yuv_range is None
        try:
            dma.luma().set_yuv_range('full')
        except ValueError:
            pass
        else:
            raise AssertionError('Accepted a range on gray data')
        image.set_yuv_range('limited')
        assert image.to_format('bgr').data == legacy and dma.yuv_range == 'full'
    print('PASS 256 neutral levels, cache invalidation, range retention and video-range default')

    values = [0, 8, 16, 32, 64, 128, 200, 235, 244, 255]
    row = b''.join(bytes([v]) * 32 for v in values)
    for fmt in ('nv12', 'nv21', 'rgb', 'rgb565', 'gray'):
        base = vg.ImageBuffer.from_bytes(row * 240 + b'\x80' * (320 * 120), 320, 240,
                                         'nv21' if fmt == 'nv21' else 'nv12').to_dma()
        base.set_yuv_range('full')
        src = base if fmt.startswith('nv') else base.luma() if fmt == 'gray' else base.to_format(fmt)
        decoded = encode_decode(src)
        steps = [decoded[(96*320 + 16 + 32*i)*3] for i in range(len(values))]
        print('DATA JPEG range', fmt, steps)
        assert max(abs(a-b) for a, b in zip(values, steps)) <= (10 if fmt == 'rgb565' else 2)

    bars = [(240, 2, 0), (0, 240, 2), (2, 0, 240), (255, 255, 254), (250, 160, 31)]
    rgb = vg.ImageBuffer.from_bytes(b''.join(bytes(c)*64 for c in bars)*240, 320, 240, 'rgb')
    frame = rgb.to_format('rgb565')
    words = frame.rgb565_view()
    assert not words.flags.writeable and words.shape == (240, 320) and words.dtype.itemsize == 2
    assert int(words[40, 32]) >> 11 == 30 and int(words[40, 160]) & 31 == 30
    decoded = encode_decode(frame)
    for i, expected in enumerate(bars):
        pos = (40*320 + 64*i + 32) * 3
        assert max(abs(a-b) for a, b in zip(decoded[pos:pos+3], expected)) <= 12
    print('PASS MPP neutral bars, packed RGB565 channel order and JPEG swatches')


def rgb_grid(image):
    return np.frombuffer(image.to_format('rgb').data, np.uint8).reshape(480, 640, 3)[::6, ::6].astype(np.float32)


def check_hardware():
    for first in (True, False):
        with vg.Camera(640, 480, 'rgb565' if first else 'nv12', isp_path='self' if first else 'main') as camera:
            camera.sub(640, 480, 'nv12' if first else 'rgb565', isp_path='main' if first else 'self')
            camera.skip(20)
            mi, si = camera.capture_info(), camera.sub_capture_info()
            native, yinfo = (mi, si) if first else (si, mi)
            assert yinfo['yuv_range'] == 'full' and yinfo['capture_format'] == 'NV12'
            assert native['capture_format'] == ('RGB565' if first else 'NV12')
            assert native['stride'] == 640 and native['frame_bytes'] == (614400 if first else 460800)
            irq = rga_count()
            for i in range(40):
                a, b = camera.snapshots_sync(latest=True)
                if not first:
                    a, b = b, a
                assert a.format == 'RGB565' and b.yuv_range == 'full'
                if not i:
                    view = a.rgb565_view()
                    initial = view.tobytes()
                    assert initial == a.data
                if i < 39:
                    del a, b
            calls = rga_count() - irq
            assert calls == (0 if first else 40), calls
            assert camera.capture_info()['timestamp_us'] == camera.sub_capture_info()['timestamp_us']
            yy, uv = b.yuv_planes()
            y = yy[::6, ::6].astype(np.float32)
            u, v = (uv[::3, ::3, k].astype(np.float32) - 128 for k in (0, 1))
            expected = [y + 1.402*v, y - .344136*u - .714136*v, y + 1.772*u]
            reference = rgb_grid(b)
            words = rgb_grid(a)
            delta = [float(np.abs(x.clip(0, 255) - reference[:, :, k]).mean()) for k, x in enumerate(expected)]
            delta565 = float(np.abs(reference - words).mean())
            print('DATA camera', native['capture_format'], 'RGA calls', calls,
                  'full-range MAE', [round(x, 3) for x in delta], 'packed', round(delta565, 3))
            # Chroma reconstruction and quantization differ at edges. Do not
            # impose a minimum brightness or any scene-specific color target.
            assert max(delta) < 2 and delta565 < 12
            del a, b, yy, uv
        assert initial == view.tobytes()
        del view
    with vg.Camera(640, 480, 'bgr', isp_path='main') as cam:
        cam.sub(640, 480, 'yuv', isp_path='self')
        cam.skip(20)
        for _ in range(8):
            a, b = cam.snapshots_sync(latest=True)
            assert a.data == b.to_format('bgr').data
            del a, b
    print('PASS both RGB565 start orders, retained storage and matching BGR/ISP paths')


if __name__ == '__main__':
    signal.alarm(60)
    check_samples()
    check_hardware()
    signal.alarm(0)
