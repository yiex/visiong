# SPDX-License-Identifier: LGPL-3.0-or-later
"""Source-only inputs needed to rebuild the two SDK packages."""
from pathlib import Path
import shutil
import sys


EXAMPLES = {
    "gui_inference.py", "gui_input.py", "gui_npu.py", "gui_simple.py", "gui_vision.py",
    "gui_widgets.py", "hdr_flip.py", "isp_ive_npu.cpp", "isp_preview.py",
    "ive_lk_tracker.py", "media_pose.py", "media_touch.py", "npu_clock.py",
    "usb_inference_pipeline.py", "usb_preview.py", "yolo11_pose.py", "yolo11_seg.py",
}
SOURCE_INPUTS = {"examples/" + name for name in EXAMPLES} | {
    "drivers/visiong_hw/Kbuild",
    "drivers/visiong_hw/Makefile",
    "drivers/visiong_hw/visiong_hw_main.c",
}


def stage(destination: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    for name in sorted(SOURCE_INPUTS):
        source = root / name
        if not source.is_file() or source.resolve() != source:
            raise ValueError(f"Expected a regular in-tree source file: {name}")
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
