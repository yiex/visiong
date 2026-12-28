# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check bounded inference, exact results, ownership and shutdown on RV1106."""
import gc
import signal
import sys
import time
import visiong as vg

from bench_camera_isp import cma_used


def signature(rows):
    return [(tuple(d.box), d.class_id, d.score) for d in rows]


def run(model_path, labels, image_path):
    def make():
        return vg.NPU("yolo11", model_path, labels)
    model = make()
    roi = (64, 48, 512, 384)
    image = vg.ImageBuffer.load(image_path).resize(640, 480).to_format("nv12")
    full = signature(model.infer(image))
    cropped = signature(model.infer(image, roi))
    assert full and cropped and full != cropped
    pipe = model.pipeline()
    del model
    gc.collect()
    assert pipe.poll() is None
    assert pipe.submit(image, 0)
    result = pipe.poll(2000)
    assert result.frame_id == 0 and signature(result.detections) == full
    assert 0 < result.inference_us <= result.latency_us
    assert pipe.poll() is None
    for i in range(1, 401):
        assert pipe.submit(image, i, roi if i == 400 else (0,0,0,0))
    pipe.close()
    pipe.close()
    result = pipe.poll()
    assert result.frame_id == 400 and signature(result.detections) == cropped
    assert not pipe.submit(image)
    st = pipe.stats()
    assert st["submitted"] == st["superseded"] + st["completed"] == 401
    assert st["superseded"] > 0 and not st["queue_copies"] and not st["busy"]
    assert st["uncollected"] == st["completed"] - 2 and st["closed"], st
    print("PASS frame IDs, model lifetime, ROI, bounded queue", st)
    del pipe
    gc.collect()

    # Use the class constructor with a temporary model, including an error
    # from the native worker. It must be reported once and permit another job.
    pipe = vg.NPUPipeline(make())
    assert pipe.submit(image, 9, (0,0,1,1))
    try:
        pipe.poll(2000)
        raise AssertionError("worker error not propagated")
    except ValueError:
        pass
    assert pipe.submit(image, 10, copy=True)
    assert signature(pipe.poll(2000).detections) == full
    cpu = vg.ImageBuffer.from_bytes(image.data, image.width, image.height, "nv12")
    assert pipe.submit(cpu, 11)
    del cpu
    gc.collect()
    result = pipe.poll(2000)
    assert result.frame_id == 11 and signature(result.detections) == full
    assert pipe.stats()["queue_copies"] == 2 and pipe.stats()["errors"] == 1
    print("PASS CPU copies and recovery from invalid ROI")

    cam = vg.Camera(640,480,"yuv")
    cam.skip(10)
    assert pipe.submit(cam.snapshot(), 12)
    cam.release()
    pipe.close()
    assert pipe.poll().frame_id == 12
    print("PASS camera release before detector drains")


if __name__ == "__main__":
    signal.alarm(40)
    before = cma_used()
    run(*sys.argv[1:4])
    gc.collect()
    print("TEST CMA delta KiB", cma_used() - before)
    signal.alarm(0)
