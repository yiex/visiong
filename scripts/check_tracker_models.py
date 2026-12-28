# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run on an idle RV1106. Use VISIONG_MODEL_DIR/nanotrack layout or a flat VG_MODEL_ROOT."""
import gc
import os
import signal
import visiong as vg

signal.alarm(60)
root = os.environ.get("VG_MODEL_ROOT", os.path.join(os.getenv("VISIONG_MODEL_DIR", "model"), "nanotrack"))
paths = [os.path.join(root, p + ".rknn") for p in ("T_model_backbone", "X_model_backbone", "model_head")]


def used_cma():
    with open("/proc/rk_cma/rk-dma-heap-cma") as stream:
        return int(stream.readlines()[1].split()[1])


def trial(tracker, img):
    box = (30, 30, 100, 100)
    tracker.init(img, box)
    assert tracker.bbox == box and tracker.score == 0
    res = tracker.track(img)
    return res.box, res.score


img = vg.ImageBuffer.create(640, 360, "rgb", (225, 112, 128))
frames = [img, img.to_format("yuv")]
start = used_cma()
expected = []
for i in range(3):
    tracker = vg.NanoTrack(*paths)
    if not expected:
        expected = [trial(tracker, im) for im in frames]
    for ids in [(1, 0, 2), (0, 2, 1), (0, 1, 1)]:
        try:
            vg.NanoTrack(*(paths[k] for k in ids))
            raise AssertionError("accepted invalid model order")
        except (ValueError, RuntimeError) as exc:
            print("TEST invalid", ids, str(exc)[:100])
    for _ in range(8):
        assert [trial(tracker, im) for im in frames] == expected
        tracker.reset()
        assert not tracker.is_initialized()
    del tracker
    gc.collect()
    print("PASS repeatable after invalid models", i, "CMA KiB", start, used_cma())
signal.alarm(0)
