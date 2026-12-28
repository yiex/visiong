# SPDX-License-Identifier: LGPL-3.0-or-later
"""Measure real RKNN inferences, including ROIs and mixed aspect ratios.

Pass model, labels and a local test image. The image stays on the board.
"""
import gc
import json
import os
import signal
import sys
import time

import visiong as vg
from bench_camera_isp import rga_count, cma_used


def detections(rows):
    return [[d.class_id, list(d.box), round(d.score, 5)] for d in rows]


def measure(model, img, roi, key, n):
    def infer():
        return model.infer(img, roi)
    before = rga_count()
    warm = detections(infer())
    first = rga_count() - before
    irq = rga_count()
    cycles = time.process_time()
    start = time.monotonic()
    for _ in range(n):
        rows = infer()
        assert detections(rows) == warm, (key, warm, detections(rows))
    ms = (time.monotonic() - start) * 1000 / n
    cpu = (time.process_time() - cycles) * 1000 / n
    irqs = (rga_count() - irq)/n
    details = model.preprocess_info() if hasattr(model, "preprocess_info") else {}
    if details:
        assert not details["padding_fill"], key
        assert details["uploaded"] == (key == "cpu_yuv"), (key, details)
        assert details["rga_ops"] == (2 if key == "unaligned" else 1), (key, details)
        assert tuple(details["roi"]) == (roi if any(roi) else (0, 0, img.width, img.height))
    print("RESULT", json.dumps(dict(key=key, detections=warm, first=first, irq=irqs,
                                    ms=round(ms,3), cpu=round(cpu,3), cma_kib=cma_used(),
                                    info=details), separators=(',',':')))
    return warm


def run():
    model_path, labels, path = sys.argv[1:4]
    model = vg.NPU(os.environ.get("VG_MODEL", "yolo11"), model_path, labels)
    src = vg.ImageBuffer.load(path)
    print("TEST source", src.width, src.height, src.format)
    bgr = src.resize(640, 480).to_format("bgr888")
    del src
    yuv = bgr.to_format("nv12")
    n = int(os.environ.get("VG_INFER_N", "8"))
    empty = (0, 0, 0, 0)
    cases = [(bgr, empty, "bgr"), (yuv, empty, "yuv"), (yuv, (80,0,480,480), "square"),
             (yuv, (64,48,512,384), "roi"), (bgr, (64,48,512,384), "bgr_roi"),
             (yuv, (96,0,448,480), "portrait"), (yuv, empty, "restore")]
    results = {}
    for img, roi, key in cases:
        results[key] = measure(model, img, roi, key, n)
    assert results["bgr"] and results["yuv"] and results["restore"] == results["yuv"]
    print("PASS stable RKNN detections after aspect changes")
    if "--extended" in sys.argv:
        c = vg.ImageBuffer.from_bytes(yuv.data, yuv.width, yuv.height, "nv12")
        assert measure(model, c, empty, "cpu_yuv", n) == results["yuv"]
        assert measure(model, yuv, (0,0,640,480), "full_roi", n) == results["yuv"]
        packed = bytearray(yuv.data)
        start = yuv.width * yuv.height
        packed[start::2], packed[start+1::2] = packed[start+1::2], packed[start::2]
        nv21 = vg.ImageBuffer.from_bytes(bytes(packed), yuv.width, yuv.height, "nv21").to_dma()
        assert measure(model, nv21, empty, "nv21", n) == results["yuv"]
        assert measure(model, nv21, (64,48,512,384), "nv21_roi", n) == results["roi"]
        odd = (33, 31, 517, 381)
        unaligned = measure(model, yuv, odd, "unaligned", n)
        assert unaligned and unaligned == detections(model.infer(yuv.to_format("rgb888"), odd))
        try:
            model.infer(yuv, (0, 0, 1, 1))
        except ValueError:
            pass
        else:
            raise AssertionError("undersized input unexpectedly accepted")
        assert measure(model, yuv, empty, "again", n) == results["yuv"]
        print("PASS CPU upload, NV21, full ROI, odd ROI, restored padding")
        # Keep the samples unchanged but ask for a different YUV interpretation.
        # With no spatial resize the fused CSC should match an explicit RGB
        # conversion followed by a padded input transfer exactly.
        yuv.set_yuv_range("full")
        nv21.set_yuv_range("full")
        full = measure(model, yuv, empty, "full_range", n)
        assert full and full == detections(model.infer(yuv.to_format("rgb888")))
        assert full == detections(model.infer(nv21))
        assert full == detections(model.infer(yuv.copy()))
        assert detections(model.infer(yuv, odd)) == detections(model.infer(yuv.to_format("rgb888"), odd))
        yuv.set_yuv_range("limited")
        assert detections(model.infer(yuv)) == results["yuv"]
        print("PASS full range NV12/NV21 and odd ROI, direct tensor CSC, legacy range restored")


if __name__ == "__main__":
    signal.alarm(90)
    run()
    gc.collect()
    print("TEST released CMA KiB", cma_used())
    signal.alarm(0)
