# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export VisionG's raw, per-stride YOLO11 segmentation/pose heads for RV1106.

Use only checkpoints you trust. No downloads. The checkpoint's own license applies.
Examples and output contract are in docs/YOLO11_RV1106.md.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import MethodType

os.environ.setdefault("ULTRALYTICS_OFFLINE", "true")
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output_names(task):
    attrs = ("dfl", "score", "coeff" if task == "seg" else "joints")
    heads = [f"vg_{attr}_s{stride}" for stride in (8, 16, 32) for attr in attrs]
    return heads + (["vg_proto_s4"] if task == "seg" else [])


def split_head(self, maps):
    # Independent quantizers. In particular a joint offset or a mask coefficient
    # must never set the quantization scale for the class probabilities.
    layers = []
    for i, x in enumerate(maps):
        layers += [self.cv2[i](x), self.cv3[i](x).sigmoid(), self.cv4[i](x)]
    if hasattr(self, "proto"):
        layers.append(self.proto(maps[0]))
    return tuple(layers)


def export_onnx(weights, task, side, output, reuse=False):
    import numpy as np
    import torch
    import onnx
    import onnxruntime as ort
    from ultralytics import YOLO

    torch.set_num_threads(3)
    net = YOLO(str(weights)).model.cpu().float().eval().fuse()
    head = net.model[-1]
    if (list(map(int, head.stride)) != [8, 16, 32] or head.reg_max != 16 or
            task == "pose" and (tuple(getattr(head, "kpt_shape", ())) != (17, 3) or head.nc != 1) or
            task == "seg" and (getattr(head, "nm", 0) != 32 or head.nc != 80)):
        raise ValueError("Expected YOLO11 COCO segmentation (80 classes, 32 masks) or COCO pose (17x3)")
    head.forward = MethodType(split_head, head)
    names = output_names(task)
    with torch.no_grad():
        sample = torch.rand((1, 3, side, side), generator=torch.Generator().manual_seed(16))
        expected = net(sample)
        if not reuse:
            torch.onnx.export(net, sample, str(output), opset_version=12, do_constant_folding=True,
                              input_names=["images"], output_names=names)
    onnx.checker.check_model(str(output))
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    if [out.name for out in session.get_outputs()] != names or len(expected) != len(names):
        raise ValueError(f"Unexpected {task} output count, names or order")
    for key, ref, got in zip(names, expected, session.run(None, {"images": sample.numpy()})):
        if tuple(ref.shape) != got.shape:
            raise ValueError(f"{key} expected {tuple(ref.shape)}, got {got.shape}")
        err = float(np.max(np.abs(ref.numpy() - got)))
        if not np.isfinite(err) or err > .005:
            raise ValueError(f"{key}: PyTorch to ONNX error {err}")
        print("ONNX", key, list(got.shape), f"max_abs={err:.6g}")
    return names


def calibration(folder, side, dest):
    import cv2
    import numpy as np

    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not images:
        raise ValueError("Provide representative calibration images")
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, path in enumerate(images):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(path)
        h, w = image.shape[:2]
        scale = side / max(h, w)
        ww, hh = max(1, round(w * scale)), max(1, round(h * scale))
        x, y = (side - ww) // 2, (side - hh) // 2
        canvas = np.full((side, side, 3), 114, np.uint8)
        canvas[y:y+hh, x:x+ww] = cv2.resize(image, (ww, hh))
        out = dest / f"{i:04d}.png"
        if not cv2.imwrite(str(out), canvas):
            raise RuntimeError(out)
        paths.append(str(out.resolve()))
    dataset = dest / "dataset.txt"
    dataset.write_text("\n".join(paths) + "\n", encoding="utf8")
    return dataset, hashlib.sha256("".join(sha(p) for p in images).encode()).hexdigest()


def build(onnx_path, output, dataset):
    from rknn.api import RKNN
    rk = RKNN(verbose=False)
    def check(code, stage):
        if code != 0:
            raise RuntimeError(f"RKNN {stage} failed with {code}")
    try:
        check(rk.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
                        target_platform="rv1106", optimization_level=3), "config")
        check(rk.load_onnx(model=str(onnx_path)), "load")
        check(rk.build(do_quantization=True, dataset=str(dataset)), "build")
        check(rk.export_rknn(str(output)), "export")
    finally:
        rk.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=["pose", "seg"])
    ap.add_argument("weights", type=Path)
    ap.add_argument("calibration", type=Path)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--out", type=Path, default=Path.cwd())
    ap.add_argument("--reuse-onnx", action="store_true")
    ap.add_argument("--onnx-only", action="store_true")
    args = ap.parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    if args.size < 224 or args.size > 640 or args.size % 32:
        ap.error("use a multiple of 32 from 224 through 640")
    args.out.mkdir(exist_ok=True, parents=True)
    base = args.out.resolve() / f"{args.weights.stem}_{args.size}"
    def artifact(ext):
        return base.with_name(base.name + ext)

    onnx_path, out = artifact(".onnx"), artifact(".rknn")
    export_onnx(args.weights.resolve(), args.task, args.size, onnx_path, args.reuse_onnx)
    if args.onnx_only:
        return
    dataset, stamp = calibration(args.calibration, args.size, artifact(".calibration"))
    build(onnx_path, out, dataset)
    info = dict(target="rv1106", scheme="visiong-yolo11-split", task=args.task,
                outputs=output_names(args.task), size=args.size, source=sha(args.weights),
                calibration=stamp, onnx=sha(onnx_path), rknn=sha(out))
    artifact(".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    print("PASS", out.name, out.stat().st_size, sha(out))


if __name__ == "__main__":
    main()
