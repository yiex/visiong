# SPDX-License-Identifier: LGPL-3.0-or-later
"""ARM integration. Pass model/yolo11 and a public photo containing people (e.g. bus.jpg)."""
import gc
import math
import os
import signal
import sys
import time
import zlib

import numpy as np

import visiong as vg


def signature(objects, x=0, y=0):
    out = []
    for item in objects:
        left, top, w, h = item.box
        out.append((item.class_id, item.label, round(item.score, 4), left - x, top - y, w, h,
                    item.mask_area, [(round(u-x, 2), round(v-y, 2), round(p, 3))
                                     for u, v, p in item.keypoints]))
    return out


def rejects(fn):
    try:
        fn()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("Expected an error")


def check_objects(objects, task, w, h):
    assert objects, task
    for d in objects:
        a, b, width, height = d.box
        assert 0 <= a < a+width <= w and 0 <= b < b+height <= h
        assert 0 < d.score <= 1 and d.label
        if task == "pose":
            assert d.label == "person" and len(d.keypoints) == 17
            assert d.mask is None and not d.mask_points and d.mask_area == 0
            for x, y, p in d.keypoints:
                assert 0 <= x < w and 0 <= y < h and 0 <= p <= 1
        else:
            assert not d.keypoints
            mask = d.mask
            assert mask.shape == (height, width) and mask.dtype == np.uint8
            assert ((mask == 0) | (mask == 255)).all()
            assert int((mask > 0).sum()) == d.mask_area
            assert all(a <= x < a+width and b <= y < b+height for x, y in d.mask_points)
            if d.mask_area:
                checksum = zlib.crc32(mask.tobytes())
                mask[:] = 0
                assert zlib.crc32(d.mask.tobytes()) == checksum
    if task == "seg":
        assert any(d.mask_area > 200 and len(d.mask_points) >= 3 for d in objects)


def run(root, photo, task, side, samples):
    path = os.path.join(root, task, f"yolo11n-{task}_{side}.rknn")
    model = vg.NPU("yolo11_" + task, path)
    assert model.model_width == side and model.model_height == side
    image = vg.ImageBuffer.load(photo).resize(384, 512).to_format("rgb888")
    before = zlib.crc32(image.to_numpy().tobytes())
    objects = model.infer(image)
    check_objects(objects, task, 384, 512)
    base = signature(objects)
    p = model.preprocess_info()
    assert p["native_split"] and tuple(p["destination"]) == (side//8, 0, side*3//4, side)
    assert p["padding_fill"] and p["run_ms"] > 0 and p["decode_ms"] >= 0
    assert zlib.crc32(image.to_numpy().tobytes()) == before

    canvas = vg.ImageBuffer.create(448, 576, "rgb")
    canvas.paste(image, 32, 16)
    roi = 32, 16, 384, 512
    shifted = model.infer(canvas, roi)
    assert signature(shifted, 32, 16) == base
    if task == "seg":
        for a, b in zip(shifted, objects):
            assert (a.mask == b.mask).all()

    pipeline = vg.NPUPipeline(model)
    try:
        pipeline.submit(canvas, 77, roi)
        frame = pipeline.poll(5000)
        assert frame is not None and frame.frame_id == 77
        assert signature(frame.detections, 32, 16) == base
        assert not pipeline.stats()["errors"]
    finally:
        pipeline.close()
    del pipeline, canvas, shifted

    rejects(lambda: objects[0].draw(image, alpha=math.nan))
    rejects(lambda: objects[0].draw(image, thickness=0))
    for fmt in ("rgb888", "bgr888", "nv12"):
        draw = image.copy() if fmt == "rgb888" else image.to_format(fmt)
        a = zlib.crc32(draw.data)
        plain = signature(model.infer(draw))
        painted = model.infer(draw, draw=True)
        assert signature(painted) == plain
        assert a != zlib.crc32(draw.data)
        for obj in painted:
            obj.draw(draw, show_box=False, show_label=False, color=(255, 35, 50))
    for copy in (False, True):
        source = np.zeros((512, 384, 3), dtype=np.uint8)
        data = vg.ImageBuffer.from_numpy(source, "bgr", copy=copy)
        old = data.numpy_view()
        objects[0].draw(data)
        assert not old.max() and not source.max() and data.numpy_view().max() > 150
        del old, source, data
    y = image.to_format("nv12")
    hold = y.luma_view()
    before = zlib.crc32(hold.tobytes())
    objects[0].draw(y)
    assert zlib.crc32(hold.tobytes()) == before != zlib.crc32(y.luma_view().tobytes())
    del hold, y
    if task == "seg":
        target = vg.ImageBuffer.create(384, 512, "rgb")
        target.draw_rectangle((0, 0, 384, 512), (0, 0, 0), 1, True)
        d = max(objects, key=lambda obj: obj.mask_area)
        d.draw(target, color=(255, 64, 36), show_box=False, show_label=False, alpha=1)
        x, y, w, h = d.box
        # NumPy color exports are BGR regardless of underlying storage.
        got = target.to_numpy()
        assert (got[y:y+h, x:x+w, 2] == d.mask).all()
        assert int((got[:, :, 2] > 0).sum()) == d.mask_area
        assert int(got[:, :, 1].max()) == 64 and int(got[:, :, 0].max()) == 36
        del target, got
    del draw, painted
    src = image.to_format("nv12")
    repeat = signature(model.infer(src))
    begin = time.monotonic()
    metrics = []
    for _ in range(samples):
        assert signature(model.infer(src)) == repeat
        info = model.preprocess_info()
        assert not info["padding_fill"] and info["native_split"]
        metrics.append(tuple(info[k] for k in ("prepare_ms", "run_ms", "decode_ms")))
    ms = 1000*(time.monotonic()-begin)/samples
    print("BENCH", task, side, "n", samples, "objects", len(repeat),
          "prepare/run/decode", tuple(round(sum(v)/samples, 3) for v in zip(*metrics)),
          "wall", round(ms, 3), "RGA", info["rga_ops"], flush=True)
    del model
    gc.collect()
    # Results must be independent of subsequent inference and model lifetime.
    check_objects(objects, task, 384, 512)
    assert signature(objects) == base
    rejects(lambda: vg.NPU("yolo11_" + ("seg" if task == "pose" else "pose"), path))


if __name__ == "__main__":
    signal.alarm(150)
    folder, picture = sys.argv[1:3]
    samples = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    os.environ.pop("VISIONG_YOLO11_SEG_MASK_TOPK", None)
    for name in ("pose", "seg"):
        for size in (320, 640):
            run(folder, picture, name, size, samples)
            gc.collect()
    print("PASS YOLO11 pose, seg, ROI, masks, async, rendering and wrong model recovery")
