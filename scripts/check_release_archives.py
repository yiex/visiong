#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import Path
import sys
import zipfile
from typing import Sequence, Set


def load_entries(path: Path) -> Set[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with zipfile.ZipFile(path) as zf:
        if zf.testzip() is not None:
            raise RuntimeError(f"archive checksum failure in {path}")
        return set(zf.namelist())


def require_any(entries: Set[str], candidates: Sequence[str], label: str) -> None:
    if not any(candidate in entries for candidate in candidates):
        raise RuntimeError(f"missing {label}: expected one of {', '.join(candidates)}")


def main(argv: Sequence[str]) -> int:
    if len(argv) != 3:
        print(
            "usage: check_release_archives.py <visiong_cpp.zip> <visiong_python.zip>",
            file=sys.stderr,
        )
        return 1

    cpp_zip = Path(argv[1]).resolve()
    py_zip = Path(argv[2]).resolve()

    cpp_entries = load_entries(cpp_zip)
    py_entries = load_entries(py_zip)

    require_any(cpp_entries, ["VISIONG_COMPONENTS.txt"], "cpp manifest")
    require_any(cpp_entries, ["cmake/VisionGConfig.cmake"], "cpp CMake config")
    require_any(cpp_entries, ["lib/libvisiong.so", "lib/libvisiong.a"], "cpp library")
    require_any(
        cpp_entries, ["drivers/visiong_hw/visiong_hw.ko"], "cpp hardware helper module"
    )
    if not any(entry.startswith("include/visiong/") for entry in cpp_entries):
        raise RuntimeError("missing public C++ headers under include/visiong/")

    require_any(py_entries, ["VISIONG_COMPONENTS.txt"], "python manifest")
    require_any(py_entries, ["_visiong.so"], "python extension module")
    require_any(py_entries, ["visiong.py"], "python shim")
    require_any(py_entries, ["visiong_hw.ko"], "python hardware helper module")
    require_any(py_entries, ["docs/IVE.md"], "IVE usage notes")
    require_any(
        py_entries, ["scripts/check_ive_gmm.py"], "IVE background-model validation"
    )
    require_any(
        py_entries, ["scripts/run_with_ive_runtime.py"], "explicit IVE runtime loader"
    )

    for entries in (cpp_entries, py_entries):
        require_any(entries, ["docs/HW_ACCEL_RV1106.md"], "RV1106 hardware guide")
        for guide in ("CHANGES_1_3_1.md", "MEDIA_INPUT.md", "USB.md", "GUI_TOUCH.md", "YOLO11_RV1106.md", "NPU_CLOCK.md", "images/touch-demo-dark.png",
                      "images/touch-vision.png", "images/touch-histogram.png",
                      "images/touch-ranges.png", "images/touch-gallery.png",
                      "images/touch-overview.png", "images/touch-npu-home.png"):
            require_any(entries, [f"docs/{guide}"], "touch and model guide")
    for script in ("check_isp_pair", "check_isp_roi", "check_sensor_modes", "check_camera_ae", "check_camera_mpp",
                   "check_camera_range", "check_ive_color", "check_ive_chain", "check_blob_masks", "bench_camera_isp",
                   "bench_ive_color", "bench_usb_detection", "check_rknn_repeat", "check_npu_pipeline",
                   "check_tensor_image", "check_gui", "check_gui_widgets", "check_gui_vision", "check_gui_controls",
                   "check_gui_camera", "check_gui_fb", "check_yolo11", "check_npu_clock",
                   "export_yolo11_rv1106", "bench_examples", "check_ncc_many", "check_overlays",
                   "check_tracker_models", "bench_gc2093_linear"):
        require_any(py_entries, [f"scripts/{script}.py"], "board diagnostics")
    with zipfile.ZipFile(py_zip) as zf:
        flags = zf.read("VISIONG_COMPONENTS.txt").decode().splitlines()
        with zipfile.ZipFile(cpp_zip) as cpp:
            if cpp.read("VISIONG_COMPONENTS.txt") != zf.read("VISIONG_COMPONENTS.txt"):
                raise RuntimeError("Mismatched C++ and Python component manifests")
        for component, header in {
            "GUI": "modules/TouchGUI.h",
            "NPU": "npu/NPUPipeline.h",
            "IVE": "modules/IVE.h",
        }.items():
            if sum(f"{component}={flag}" in flags for flag in ("ON", "OFF")) != 1:
                raise RuntimeError(f"Invalid manifest setting for {component}")
            if (f"include/visiong/{header}" in cpp_entries) != (f"{component}=ON" in flags):
                raise RuntimeError(f"Header does not match components: {header}")
        for name, requirements in {
            "media_pose": {"NPU=ON"},
            "media_touch": {"NPU=ON", "GUI=ON"},
            "ive_lk_tracker": {"IVE=ON"},
            "gui_vision": {"GUI=ON"},
            "usb_inference_pipeline": {"IVE=ON", "NPU=ON"},
        }.items():
            if (f"examples/{name}.py" in py_entries) != requirements.issubset(flags):
                raise RuntimeError(f"Example does not match components: {name}")
        for path in py_entries:
            if path.startswith("examples/") and path.endswith(".py"):
                compile(zf.read(path), path, "exec")
        if "GUI=ON" in flags:
            for example in ("gui_simple", "gui_input", "gui_widgets", "gui_vision"):
                require_any(py_entries, [f"examples/{example}.py"], "touch example")
        if "NPU=ON" in flags:
            for example in ("yolo11_pose", "yolo11_seg", "npu_clock"):
                require_any(py_entries, [f"examples/{example}.py"], "model example")
            if "GUI=ON" in flags:
                require_any(py_entries, ["examples/gui_inference.py"], "touch inference example")
                require_any(py_entries, ["examples/gui_npu.py"], "touch clock example")
        if "IVE=ON" in flags and "NPU=ON" in flags:
            require_any(py_entries, ["examples/usb_inference_pipeline.py"], "USB pipeline example")
            require_any(cpp_entries, ["examples/isp_ive_npu.cpp"], "camera consumer")
            require_any(cpp_entries, ["include/visiong/npu/NPUPipeline.h"], "public async pipeline API")
    print(f"release archives look good: {cpp_zip.name}, {py_zip.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
