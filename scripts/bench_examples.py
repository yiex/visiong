# SPDX-License-Identifier: LGPL-3.0-or-later
"""Repeatable on-device VisionG workloads. Use an idle RV1106 with the example models.
Run from a flat directory of model files, or use the original example/model tree.
Print timings and fingerprints only. No camera, display, filesystem writes or clock changes.
"""
import gc
import hashlib
import os
import signal
import sys
import time

import numpy as np
import visiong as vg


def model(name):
    if os.path.isfile(name):
        return name
    root = os.environ.get('VG_MODEL_ROOT', os.environ.get('VISIONG_MODEL_DIR', 'model'))
    for folder, _, files in os.walk(root):
        if name in files:
            return os.path.join(folder, name)
    raise FileNotFoundError(name)


def cma():
    with open('/proc/rk_cma/rk-dma-heap-cma') as stream:
        return int(stream.readlines()[1].split()[1])


def image(w=640, h=360, mode='yuv', text=False):
    src = np.full((h, w, 3), 222, dtype=np.uint8)
    if not text:
        for i in range(24):
            x, y = (i * 73) % (w-50), (i * 47) % (h-70)
            src[y:y+64, x:x+46] = [(i*71)%256, (i*37)%256, (i*11)%256]
    frame = vg.ImageBuffer.from_numpy(src).to_dma()
    if text:
        for x,y,label in [(20,80,"VISION 2026"), (140,205,"ABC 123")]:
            frame.draw_string(x, y, label, color=(0,0,0),scale=1.6, thickness=3)
    return frame.to_format(mode)


def bench(name, f, n=24, warmup=4):
    for i in range(warmup):
        f()
    samples, outputs = [], []
    start = cma()
    for i in range(n):
        t = time.monotonic_ns()
        result = f()
        samples.append((time.monotonic_ns()-t)*1.e-6)
        outputs.append(result)
    stamp = hashlib.sha256(repr(outputs).encode()).hexdigest()[:16]
    samples.sort()
    print('BENCH', name, 'ms', round(samples[n//2],3), 'p95', round(samples[(n*95-1)//100],3),
          'n', n, 'hash', stamp, 'out', len(str(outputs[-1])), 'cma', start, cma(),flush=True)


def nano():
    t = vg.NanoTrack(*[model(p+'.rknn') for p in ('T_model_backbone','X_model_backbone','model_head')])
    src = image()
    for label,box in [('center',(240,135,160,90)),('edge',(10,6,95,80)),('inner',(275,130,70,70))]:
        t.init(src,box)
        def step():
            r = t.track(src)
            return (tuple(r.box), float(r.score))
        bench('nano-'+label,step,80)


def motion():
    """Use the same 48-frame path for each build. The center coordinates are known."""
    import math
    tracker = vg.NanoTrack(*[model(p + '.rknn') for p in ('T_model_backbone', 'X_model_backbone', 'model_head')])
    for move in (0, 2):
        errors, scores, times = [], [], []
        for j in range(49):
            dx = min(j, 48 - j) * move
            im = vg.ImageBuffer.create(640, 360, 'rgb', (190, 200, 210))
            x, y = 265 + dx, 130 + dx // 3
            im.draw_rectangle(x, y, 92, 84, (120, 21, 200), fill=True)
            im.draw_rectangle(x + 5, y + 4, 36, 45, (240, 155, 60), fill=True)
            im.draw_circle(x + 65, y + 55, 18, (255, 255, 165), fill=True)
            im.draw_line(x + 5, y + 76, x + 87, y + 7, (27, 8, 5), 4)
            if not j:
                tracker.init(im, (x, y, 92, 84))
                continue
            start = time.monotonic_ns()
            result = tracker.track(im)
            times.append((time.monotonic_ns() - start) * 1e-6)
            a, b, w, h = result.box
            errors.append(math.hypot(x + 46 - a - w/2, y + 42 - b - h/2))
            scores.append(result.score)
        print('BENCH motion', move, 'mean err px', round(sum(errors)/len(errors), 2),
              'max', round(max(errors), 2), 'avg score', round(sum(scores)/len(scores), 3),
              'avg ms', round(sum(times)/len(times), 3))


def ocr():
    t=vg.PPOCR(det_model_path=model('ppocrv3_det.rknn'), rec_model_path=model('ppocrv4_rec.rknn'),
               dict_path=model('ppocr_keys_v1.txt'), det_threshold=.3, box_threshold=.5, use_dilate=True,
               rec_fast_max_ratio=9., rec_fast_enable_fallback=True, rec_fast_fallback_score_thresh=.2,
               model_input_format='rgb', det_unclip_ratio=1.6)
    for text in [False, True]:
        src=image(text=text)
        def step():
            return [(tuple(v.rect),v.quad,v.text,v.det_score,v.text_score) for v in t.infer(src)]
        bench('ocr-'+('text' if text else 'shapes'),step,16,2)


def mlsd():
    src=image()
    for sz in ['large','tiny']:
        net = vg.NPU('mlsd',model('mlsd_320_'+sz+'.rknn'))
        def step():
            return [(l.x1,l.y1,l.x2,l.y2) for l in net.infer_lines(src,score_threshold=.25,
                     distance_threshold=30.,model_format='rgb')]
        bench('mlsd-'+sz, step,24)
        del net


def misc():
    src=image()
    bench('copy',lambda: src.copy().width)
    bench('blobs',lambda: [(b.x,b.y,b.w,b.h,b.code,b.pixels) for b in
          src.find_blobs([(0,131,161,255,0,255)],area_threshold=150,pixels_threshold=150)])
    def draw():
        for i in range(16):
            src.draw_rectangle(i*15,i*14,120,64,color=(0,255,0),thickness=2)
            src.draw_string(i*15, i*14+20,'Score 0.94',color=(0,255,0),scale=.6,thickness=1)
    bench('draw16',draw)
    frame=image(640,640,'gray')
    tmpls=[frame.copy() for _ in range(5)]
    ive=vg.IVE()
    bench('ncc5',lambda: [ive.ncc(frame, tpl) for tpl in tmpls])


def lpr():
    src=image(640,240,'rgb')
    net=vg.NPU('lprnet',model('lprnet.rknn'))
    bench('lpr',lambda: net.recognize_plate(src),60)


def yolo():
    src=image(320,320,'rgb')
    net=vg.NPU('yolov5',model('yolov5n_coco80_640.rknn'),model('coco_80_labels_list.txt'), box=.5)
    bench('yolo',lambda: [(d.box,d.label,d.score) for d in net.infer(src,model_format='rgb')],12,2)


if __name__=='__main__':
    cases={f.__name__:f for f in [nano,motion,ocr,mlsd,misc,lpr,yolo]}
    for case in sys.argv[1:] or list(cases):
        signal.alarm(60)
        print('TEST',case, 'CMA',cma(),flush=True)
        cases[case]()
        gc.collect()
        signal.alarm(0)
    print('PASS example benchmarks', cma())
