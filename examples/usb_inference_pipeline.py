# SPDX-License-Identifier: LGPL-3.0-or-later
"""VigIDE USB preview with RVE on every frame and latest-frame YOLO11n.

Place yolo11n_coco80_640.rknn and coco_80_labels_list.txt in the project.
Use VigIDE's normal stop button. No serial quit protocol is needed.
"""
import visiong as vg


def run():
    model = vg.NPU("yolo11", "yolo11n_coco80_640.rknn", "coco_80_labels_list.txt")
    ive = vg.IVE()
    camera = vg.Camera(640, 480, "yuv")
    display = vg.DisplayUSB(jpeg_quality=75)
    detector = model.pipeline()
    frame_id = 0
    try:
        camera.skip(15)
        while True:
            frame = camera.snapshot_latest()
            # Both workers retain a read-only reference to this exposure.
            display.submit(frame)
            detector.submit(frame, frame_id)
            counts = ive.hist(ive.threshold(frame.luma(), 96))
            result = detector.poll()
            if result is not None:
                # Detections refer to an earlier exposure. Do not draw on a
                # frame that the encoder or the NPU is still reading.
                print("frame", frame_id, "bright", counts[255], "detected on",
                      result.frame_id, "objects", len(result.detections))
            frame_id += 1
            del frame
    finally:
        detector.close()
        display.close()
        camera.release()


if __name__ == "__main__":
    run()
