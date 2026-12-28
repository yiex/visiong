# SPDX-License-Identifier: LGPL-3.0-or-later
"""Benchmark simultaneous USB preview and real detector work with VigIDE.
Set VG_MODEL_DIR to a folder holding the YOLO11n model and its COCO labels.
The default uses live camera frames. VG_DETECTION_SOURCE=fixed additionally
requires a known 640x640 bus.jpg for repeatability during live streaming.
Use ive / ive_dual for an extra RVE mask and histogram on every detector input.
Use color / color_dual with VG_PREVIEW_FMT=nv21 for HSV tracking and YOLO.
Use roi for a full preview plus the bottom-right ISP region into RVE and RKNN.
"""
import json
import os
import signal
import time
import visiong as vg
import _visiong


def resources():
    with open("/proc/rk_cma/rk-dma-heap-cma") as src:
        cma = int(src.read(64).splitlines()[1].split()[1])
    with open("/proc/self/status") as src:
        rss = next(int(s.split()[1]) for s in src if s.startswith("VmRSS:"))
    return cma, rss, len(os.listdir("/proc/self/fd"))


def run():
    width, height = map(int, os.getenv("VG_PREVIEW_SIZE", "640x480").split("x"))
    count = int(os.getenv("VG_PREVIEW_N", "300"))
    folder = os.getenv("VG_MODEL_DIR", ".")
    source = os.getenv("VG_DETECTION_SOURCE", "shared")
    fixed = source in ("fixed", "fixed_dma")
    dual = source in ("dual", "ive_dual", "color_dual", "roi")
    color = source in ("color", "color_dual")
    engine = vg.IVE() if color or source in ("ive", "ive_dual", "roi") else None
    samples = []
    pipeline = os.getenv("VG_PREVIEW_MODE", "latest") == "latest"
    model = vg.NPU("yolo11", folder + "/yolo11n_coco80_640.rknn", folder + "/coco_80_labels_list.txt")
    if fixed:
        test = vg.ImageBuffer.load(folder + "/bus.jpg")
        reference = [(r.class_id, r.box, r.score) for r in model.infer(test)]
        assert reference
        if source == "fixed_dma":
            test = test.to_dma()
    fmt = os.getenv("VG_PREVIEW_FMT", "yuv")
    camera = vg.Camera(width, height, fmt, isp_path="main" if dual else "auto", sensor_mode="full")
    display = vg.DisplayUSB(75)
    pipe = model.pipeline() if pipeline else None
    print("TEST preview", os.path.dirname(_visiong.__file__), source, width, height, flush=True)
    results = []
    last = -1

    def consume(result):
        nonlocal last
        if result is None:
            return
        assert result.frame_id > last
        last = result.frame_id
        if fixed:
            assert reference == [(r.class_id, r.box, r.score) for r in result.detections]
        results.append(result.latency_us)

    try:
        if source == "roi":
            camera.sub(640, 640, "yuv", isp_path="self", isp_roi=(1280, 440, 640, 640))
            assert tuple(camera.sub_capture_info()["crop"]) == (1280, 440, 640, 640)
        elif dual:
            camera.sub(640, 360 if width * 9 == height * 16 else 480, fmt, isp_path="self")
        camera.skip(18)
        cpu = time.process_time()
        start = time.monotonic()
        for frame_id in range(count):
            cmd = vg.read_command()
            if cmd == "ping":
                print("TEST pong", frame_id, flush=True)
            elif cmd and cmd.startswith("q=") and cmd[2:].isdigit():
                display.quality = int(cmd[2:])
                print("TEST quality", display.quality, flush=True)
            if dual:
                preview, image = camera.snapshots_sync(latest=True)
            else:
                preview = camera.snapshot_latest()
                image = test if fixed else preview
            if pipe:
                consume(pipe.poll())
                assert pipe.submit(image, frame_id)
                assert display.submit(preview)
            else:
                t = time.monotonic_ns()
                model.infer(image)
                results.append((time.monotonic_ns() - t) // 1000)
                assert display.display(preview)
            if color:
                # Two opaque test thresholds. Never use object counts for FPS validation.
                image.find_blobs([(55, 105, 115, 255, 130, 255), (145, 195, 110, 255, 128, 255)],
                                 merge=False, erode_size=3, dilate_size=3)
            elif engine:
                mask = engine.threshold(image.luma(), 96)
                hist = engine.hist(mask)
                assert hist[0] + hist[255] == image.width * image.height
                del mask
            del image, preview
            if (frame_id + 1) % 120 == 0:
                samples.append(resources())
        elapsed = time.monotonic() - start
        cpu = time.process_time() - cpu
        during = len(results)
        if pipe:
            consume(pipe.poll())
            pipe.close()
            consume(pipe.poll())
            assert last == count - 1
        assert display.flush()
        results.sort()
        cap = camera.capture_info()
        if dual:
            aux = camera.sub_capture_info()
            print("DATA synchronized output", aux["crop"], "copies", aux["cpu_copies"],
                  "gaps", aux["sequence_gaps"], "timestamp delta", cap["timestamp_us"] - aux["timestamp_us"])
            assert cap["timestamp_us"] == aux["timestamp_us"]
            assert aux["requeue_errors"] == aux["damaged"] == 0
        stats = pipe.stats() if pipe else {}
        if samples:
            print("DATA warmed CMA KiB, RSS KiB, FDs (min,max)", [(min(col), max(col)) for col in zip(*samples)])
        if engine:
            print("DATA RVE", engine.stats())
        print("RESULT", json.dumps(dict(
            source=source, frames=count, fps=round(count/elapsed,2),
            cpu_ms=round(cpu*1000/count,3), detect_fps=round(during/elapsed,2),
            latency_ms=round(results[len(results)//2]/1000,2),
            p95_ms=round(results[len(results)*95//100]/1000,2),
            copies=cap["cpu_copies"], errors=cap["requeue_errors"] + cap["damaged"],
            npu=stats, usb=display.stats())), flush=True)
        assert cap["requeue_errors"] == cap["damaged"] == 0
        if color:
            state = engine.stats()
            if fmt == "nv21" and not cap["cpu_copies"]:
                assert state["csc_inputs_dma"] == count
            assert state["csc_outputs_dma"] == count
            assert state["gray_inputs_dma"] == state["gray_outputs_dma"] == 4 * count
        elif engine:
            assert engine.stats()["gray_inputs_dma"] == 2 * count
            assert engine.stats()["gray_outputs_dma"] == count
        if pipe:
            assert stats["completed"] + stats["superseded"] == count and not stats["errors"]
            if source == "fixed_dma":
                assert stats["queue_copies"] == 0
    finally:
        if pipe:
            pipe.close()
        display.close()
        camera.release()


if __name__ == "__main__":
    signal.alarm(45)
    run()
    signal.alarm(0)
