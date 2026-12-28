# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise MPP and DisplayUSB without a camera, network, image or model.

Start in VigIDE. The top strip contains eight full-range swatches. The area
below uses deterministic texture. Only two DMA images are created, before
timing starts. The defaults run for about 10 seconds.
"""
import json
import os
import signal
import time

import visiong as vg


def make_pattern(w, h, nv21, phase, density):
    # Black, near-black, white, red, green, blue, near-white and a phase marker.
    swatches = [(0, 128, 128), (16, 128, 128), (255, 128, 128), (76, 85, 255),
                (150, 44, 21), (29, 255, 107), (235, 128, 128), (64 + 128 * phase, 128, 128)]
    ys = b''.join(bytes([y]) * (w // 8) for y, u, v in swatches)
    uv = b''.join(bytes((v, u) if nv21 else (u, v)) * (w // 16) for y, u, v in swatches)
    tile = bytes(28 + (((i * 73) ^ (i >> 3) * 211 ^ (i // 5) ^ (phase * 203)) % 200)
                 for i in range(4096))
    lines = (h - 64) * density // 100
    texture = b''.join(tile[i:i + w] for i in ((row * 883) % 2048 for row in range(lines)))
    rest = w * (h - 64) - len(texture)
    packed = ys * 64 + texture + b'\x80' * rest + uv * 32 + b'\x80' * (w * (h - 64) // 2)
    image = vg.ImageBuffer.from_bytes(packed, w, h, 'nv21' if nv21 else 'nv12').to_dma()
    image.set_yuv_range('full')
    return image


def run():
    width, height = map(int, os.getenv('VG_PREVIEW_SIZE', '640x480').split('x'))
    count = int(os.getenv('VG_PREVIEW_N', '600'))
    fmt = os.getenv('VG_PREVIEW_FMT', 'nv12')
    density = int(os.getenv('VG_PATTERN_PERCENT', '50'))
    if fmt not in ('nv12', 'nv21') or (width, height) not in ((640, 480), (1280, 720), (1920, 1080)):
        raise ValueError('Use nv12 or nv21 at 640x480, 1280x720 or 1920x1080')
    if not 0 <= density <= 100 or not 2 <= count <= 1800:
        raise ValueError('Use 0..100 percent texture and 2..1800 frames')
    frames = [make_pattern(width, height, fmt == 'nv21', p, density) for p in range(2)]
    display = vg.DisplayUSB(75)
    print('TEST preview', os.path.dirname(vg.__file__), fmt, width, height, 'pattern', density,
          flush=True)
    try:
        start = time.monotonic()
        cpu = time.process_time()
        for n in range(count):
            cmd = vg.read_command()
            if cmd == 'ping':
                print('TEST pong', n, flush=True)
            elif cmd and cmd.startswith('q=') and cmd[2:].isdigit():
                display.quality = max(1, min(100, int(cmd[2:])))
                print('TEST quality', display.quality, flush=True)
            remaining = start + n / 60.0 - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            if not display.submit(frames[n % 2]):
                raise RuntimeError('Preview submission failed')
        if not display.flush():
            raise RuntimeError('Preview did not drain')
        duration = time.monotonic() - start
        cost = time.process_time() - cpu
        stats = display.stats()
        assert stats['errors'] == stats['queue_copies'] == stats['staged_inputs'] == 0
        assert stats['sent'] + stats['superseded'] == count
        result = dict(pattern=density, fmt=fmt, frames=count, fps=round((count - 1) / duration, 2),
                      cpu_ms=round(1000 * cost / count, 3), usb=stats)
        print('RESULT', json.dumps(result), flush=True)
    finally:
        display.close()


if __name__ == '__main__':
    signal.alarm(45)
    run()
    signal.alarm(0)
