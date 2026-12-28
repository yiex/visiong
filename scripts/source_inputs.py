# SPDX-License-Identifier: LGPL-3.0-or-later
"""Source-only inputs needed to rebuild the two SDK packages."""
from pathlib import Path
import shutil
import sys


# Declare the build components once for source and binary packaging.
# 源码与二进制发布共用一份示例及组件清单。
EXAMPLE_GROUPS = {
    (): (
        "apriltags.py", "blobs_offline.cpp", "blobs_offline.py", "find_blobs.py",
        "hdr_flip.py", "isp_preview.py", "media_blobs.py", "qrcodes.py", "usb_preview.py",
    ),
    ("GUI",): ("gui_input.py", "gui_simple.py", "gui_vision.py", "gui_widgets.py"),
    ("IVE",): ("ive_lk_tracker.py", "ive_ncc.py"),
    ("NPU",): (
        "lprnet.py", "media_pose.py", "mlsd.py", "npu_clock.py", "ppocr.py",
        "yolo_detect.py", "yolo11_pose.py", "yolo11_seg.py",
    ),
    ("GUI", "NPU"): ("gui_inference.py", "gui_npu.py", "media_touch.py", "nanotrack.py"),
    ("IVE", "NPU"): ("isp_ive_npu.cpp", "usb_inference_pipeline.py"),
}
EXAMPLES = {name for group in EXAMPLE_GROUPS.values() for name in group}
SOURCE_INPUTS = {"examples/" + name for name in EXAMPLES} | {
    "drivers/visiong_hw/Kbuild",
    "drivers/visiong_hw/Makefile",
    "drivers/visiong_hw/visiong_hw_main.c",
}


def package_examples(components, suffix):
    return {
        "examples/" + name
        for required, files in EXAMPLE_GROUPS.items()
        if set(required) <= components
        for name in files if name.endswith(suffix)
    }


def copy_inputs(destination: Path, names) -> None:
    root = Path(__file__).resolve().parents[1]
    for name in sorted(names):
        source = root / name
        if not source.is_file() or source.resolve() != source:
            raise ValueError(f"Expected a regular in-tree source file: {name}")
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def stage(destination: Path) -> None:
    copy_inputs(destination, SOURCE_INPUTS)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        stage(Path(sys.argv[1]))
    elif len(sys.argv) == 7 and sys.argv[1] == "--examples":
        settings = dict(zip(("IVE", "NPU", "GUI"), sys.argv[4:]))
        if not set(settings.values()) <= {"ON", "OFF"}:
            raise SystemExit("Expected ON or OFF for each component")
        enabled = {key for key, value in settings.items() if value == "ON"}
        copy_inputs(Path(sys.argv[2]), package_examples(enabled, ".py"))
        copy_inputs(Path(sys.argv[3]), package_examples(enabled, ".cpp"))
    else:
        raise SystemExit("usage: source_inputs.py DEST | --examples PY_DIR CPP_DIR IVE NPU GUI")
