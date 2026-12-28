# SPDX-License-Identifier: LGPL-3.0-or-later
"""VisionG RV1106 camera bench. Run on an idle board, no images are saved.

python3 -B bench_camera_isp.py 640x480:yuv:auto:self 640x640:gray
Use VG_BENCH_N=180 for a longer measurement. Load the firmware AIQ
compatibility library when running outside the script launcher.
"""
import fcntl
import json
import os
import re
import struct
import sys
import time
import visiong as vg
import _visiong


def read(path, limit=4096):
    with open(path, 'r') as stream:
        return stream.read(limit)


def rga_count():
    for row in read('/proc/interrupts', 16384).splitlines():
        if row.rstrip().endswith("rga2"):
            return int(row.split()[1])
    raise RuntimeError('RGA interrupt counter missing')


def cma_used():
    return int(read('/proc/rk_cma/rk-dma-heap-cma', 64).splitlines()[1].split()[1])


def sensor_controls():
    nodes = '/sys/class/video4linux'
    node, = [n for n in os.listdir(nodes) if 'gc2093' in read(nodes+'/'+n+'/name')]
    fd = os.open('/dev/'+node, os.O_RDONLY)
    try:
        return [struct.unpack('Ii', fcntl.ioctl(fd, 0xc008561b, struct.pack('Ii', cid, 0)))[1]
                for cid in (0x980911, 0x9e0903, 0x9e0901)]
    finally:
        os.close(fd)


def crop_window(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        # VIDIOC_G_SELECTION, VIDEO_CAPTURE, CROP. Also used on multiplanar nodes.
        raw = fcntl.ioctl(fd, 0xc040565e, struct.pack('IIIiiII9I', 1, 0, 0, *([0]*13)))
        return list(struct.unpack_from('iiII', raw, 12))
    finally:
        os.close(fd)


def run(spec, count):
    wh, fmt, crop, path, *rest = (spec.split(':') + ['']*4)[:5]
    w,h = (int(i) for i in wh.split('x'))
    fmt, crop, path = fmt or 'yuv', (crop or 'auto').replace('/', ':'), path or 'auto'
    cma0 = cma_used()
    begin = time.monotonic()
    camera = vg.Camera(w, h, fmt, False, crop, path)
    try:
        if rest and rest[0]:
            camera.set_frame_rate(int(rest[0]))
        frame = camera.snapshot()
        first = time.monotonic() - begin
        assert frame.is_valid()
        del frame
        start_irq = rga_count()
        camera.skip(48)
        skip_irq = rga_count() - start_irq
        start_irq = rga_count()
        t = time.monotonic()
        cpu = time.process_time()
        for i in range(count):
            frame = camera.snapshot()
            assert frame.is_valid() and (frame.width, frame.height) == (camera.target_width, camera.target_height)
        cpu = time.process_time() - cpu
        elapsed = time.monotonic() - t
        irq = rga_count() - start_irq
        isp = read('/proc/rkisp-vir0', 16384)
        print(isp, flush=True)
        result = dict(spec=spec, path=camera.isp_path, capture=[camera.actual_width, camera.actual_height],
                      target=[camera.target_width,camera.target_height], format=frame.format,
                      crop=crop_window(camera.device_path), fps=round(count/elapsed,2),
                      cpu_ms=round(1000*cpu/count,3), first_ms=round(first*1000,1),
                      cma_kib=cma_used()-cma0, skip_irq=skip_irq, n=count, irq=irq,
                      ae=camera.get_exposure_mode(), ms=round(camera.get_exposure_time()*1000,3),
                      gain=camera.get_exposure_gain(), sensor=sensor_controls(),
                      isp_errors=int(re.search(r'ErrCnt:(\d+)', isp).group(1)))
        if hasattr(camera, 'capture_info'):
            result['info'] = camera.capture_info()
        if fmt in ('gray','yuv'):
            # .numpy_view() may convert NV12 to BGR on older builds. Use the raw
            # Y plane only, outside the timing and RGA measurement window.
            y_size = frame.width * frame.height
            y = frame.data[:y_size:37]
            avg = sum(y)/len(y)
            result['y'] = round(avg, 3)
            result['dev'] = round((sum((v-avg)**2 for v in y)/len(y))**0.5, 3)
        del frame
        print("RESULT", json.dumps(result, separators=(',',':')), flush=True)
    finally:
        camera.release()
    return result


if __name__ == '__main__':
    print('PROBE', _visiong.__file__, vg.__version__, flush=True)
    n = int(os.getenv('VG_BENCH_N', '120'))
    assert 2 <= n <= 100000
    for item in sys.argv[1:] or ['640x480', '640x640', '640x360', '320x240:gray', '640x480:bgr']:
        run(item, n)
