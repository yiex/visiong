#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-3.0-or-later
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
BUILD_DIR=${1:-build}
OUT_DIR=${2:-${ROOT_DIR}}
CPP_ZIP_NAME=${3:-visiong_cpp.zip}
PY_ZIP_NAME=${4:-visiong_python.zip}

if [[ "${OUT_DIR}" != /* ]]; then
    OUT_DIR="${ROOT_DIR}/${OUT_DIR}"
fi
OUT_DIR=$(mkdir -p "${OUT_DIR}" && cd "${OUT_DIR}" && pwd)

require_tool() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "Error: required tool not found: $1" >&2
        exit 1
    fi
}

cache_get() {
    local key=$1
    local line
    line=$(grep -E "^${key}:" "${BUILD_DIR}/CMakeCache.txt" | tail -n 1 || true)
    if [[ -z "${line}" ]]; then
        return 1
    fi
    printf '%s\n' "${line#*=}"
}

copy_common_docs() {
    local dst=$1
    local item
    for item in LICENSE THIRD_PARTY_NOTICES.md README.md licenses; do
        if [[ -e "${ROOT_DIR}/${item}" ]]; then
            cp -a "${ROOT_DIR}/${item}" "${dst}/"
        fi
    done
    mkdir -p "${dst}/docs" "${dst}/examples"
    cp -f "${ROOT_DIR}/examples/usb_preview.py" "${dst}/examples/"
    cp -f "${ROOT_DIR}/examples/isp_preview.py" "${dst}/examples/"
    cp -f "${ROOT_DIR}"/docs/{CHANGES_1_3_1,HW_ACCEL_RV1106,GUI_TOUCH,YOLO11_RV1106,NPU_CLOCK,MEDIA_INPUT}.md "${dst}/docs/"
    mkdir -p "${dst}/docs/images"
    cp -f "${ROOT_DIR}"/docs/images/touch-*.png "${dst}/docs/images/"
    for item in "${ROOT_DIR}"/docs/IVE*.md "${ROOT_DIR}"/docs/USB.md; do
        [[ -f "${item}" ]] && cp -f "${item}" "${dst}/docs/"
    done
}

copy_tree_contents() {
    local src=$1
    local dst=$2
    if [[ -d "${src}" ]]; then
        mkdir -p "${dst}"
        cp -a "${src}/." "${dst}/"
    fi
}

write_component_manifest() {
    local dst=$1
    local ive_flag=$2
    local npu_flag=$3
    local gui_flag=$4
    cat > "${dst}/VISIONG_COMPONENTS.txt" <<MANIFEST
VisionG release components

IVE=${ive_flag}
NPU=${npu_flag}
GUI=${gui_flag}
MANIFEST
}

require_tool zip
require_tool grep

if [[ ! -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
    echo "Error: ${BUILD_DIR}/CMakeCache.txt not found. Run CMake build first." >&2
    exit 1
fi

if [[ ! -f "${BUILD_DIR}/libvisiong.so" && ! -f "${BUILD_DIR}/libvisiong.a" ]]; then
    echo "Error: libvisiong artifacts are missing in ${BUILD_DIR}." >&2
    exit 1
fi

if [[ ! -f "${BUILD_DIR}/_visiong.so" || ! -f "${BUILD_DIR}/visiong.py" ]]; then
    echo "Error: Python artifacts (_visiong.so and visiong.py) are missing in ${BUILD_DIR}." >&2
    exit 1
fi

VISIONG_HW_KO=""
for candidate in \
    "${BUILD_DIR}/visiong_hw.ko" \
    "${ROOT_DIR}/drivers/visiong_hw/visiong_hw.ko"; do
    if [[ -f "${candidate}" ]]; then
        VISIONG_HW_KO="${candidate}"
        break
    fi
done
if [[ -z "${VISIONG_HW_KO}" ]]; then
    echo "Error: visiong_hw.ko is missing. Build it with scripts/build_visiong_hw_module.sh first." >&2
    exit 1
fi

TMP_DIR=$(mktemp -d)
CPP_STAGE="${TMP_DIR}/cpp"
PY_STAGE="${TMP_DIR}/python"
mkdir -p "${CPP_STAGE}/include" "${CPP_STAGE}/lib" "${CPP_STAGE}/cmake" "${CPP_STAGE}/drivers/visiong_hw" "${PY_STAGE}"

VISIONG_ENABLE_IVE=$(cache_get VISIONG_ENABLE_IVE || echo ON)
VISIONG_ENABLE_NPU=$(cache_get VISIONG_ENABLE_NPU || echo ON)
VISIONG_ENABLE_GUI=$(cache_get VISIONG_ENABLE_GUI || echo ON)

copy_common_docs "${CPP_STAGE}"
copy_common_docs "${PY_STAGE}"

cp -a "${ROOT_DIR}/include/." "${CPP_STAGE}/include/"
mkdir -p "${CPP_STAGE}/include/visiong/common"
if [[ -f "${BUILD_DIR}/generated/visiong/common/build_config.h" ]]; then
    cp -f "${BUILD_DIR}/generated/visiong/common/build_config.h" "${CPP_STAGE}/include/visiong/common/build_config.h"
fi

if [[ "${VISIONG_ENABLE_IVE}" == "ON" ]]; then
    :
else
    rm -f "${CPP_STAGE}/include/visiong/modules/IVE.h"
fi
if [[ "${VISIONG_ENABLE_NPU}" == "ON" ]]; then
    :
else
    rm -rf "${CPP_STAGE}/include/visiong/npu"
fi
if [[ "${VISIONG_ENABLE_GUI}" != "ON" ]]; then
    rm -f "${CPP_STAGE}/include/visiong/modules/TouchGUI.h"
fi

[[ -f "${BUILD_DIR}/libvisiong.so" ]] && cp -f "${BUILD_DIR}/libvisiong.so" "${CPP_STAGE}/lib/"
[[ -f "${BUILD_DIR}/libvisiong.a" ]] && cp -f "${BUILD_DIR}/libvisiong.a" "${CPP_STAGE}/lib/"

for cmake_file in VisionGConfig.cmake VisionGConfigVersion.cmake VisionGTargets.cmake; do
    if [[ -f "${BUILD_DIR}/${cmake_file}" ]]; then
        cp -f "${BUILD_DIR}/${cmake_file}" "${CPP_STAGE}/cmake/${cmake_file}"
    fi
done
if [[ -f "${ROOT_DIR}/cmake/rv1106_toolchain.cmake" ]]; then
    cp -f "${ROOT_DIR}/cmake/rv1106_toolchain.cmake" "${CPP_STAGE}/cmake/"
fi

write_component_manifest "${CPP_STAGE}" "${VISIONG_ENABLE_IVE}" "${VISIONG_ENABLE_NPU}" "${VISIONG_ENABLE_GUI}"

cp -f "${BUILD_DIR}/_visiong.so" "${PY_STAGE}/_visiong.so"
cp -f "${BUILD_DIR}/visiong.py" "${PY_STAGE}/visiong.py"
mkdir -p "${PY_STAGE}/scripts" "${PY_STAGE}/examples"
for item in audit_ive_coverage.py capture_ive_gradients.py capture_ive_hsv.py \
    capture_ive_yuv.py check_ive_csc.py check_ive_csc_422_chunks.py \
    check_ive_edges_logic.py check_ive_extended.py check_ive_gmm.py \
    check_ive_hsv_reference.py check_ive_modes.py ive_hsv_reference.py \
    check_gui.py check_gui_widgets.py check_gui_vision.py check_gui_controls.py check_gui_camera.py check_gui_fb.py check_yolo11.py export_yolo11_rv1106.py \
    bench_examples.py check_ncc_many.py check_overlays.py check_npu_clock.py check_tracker_models.py bench_gc2093_linear.py \
    bench_camera_isp.py bench_frame_access.py bench_ive_color.py bench_usb_preview.py \
    bench_usb_detection.py check_camera_ae.py check_camera_range.py check_camera_ive.py check_ive_threads.py \
    check_camera_mpp.py check_camera_queue.py check_camera_sync.py check_dma_upload.py \
    check_isp_pair.py check_isp_roi.py check_sensor_modes.py check_gc2093_hdr.py check_frame_views.py check_blob_masks.py \
    check_ive_chain.py check_ive_color.py check_mpp_path.py check_preview_queue.py \
    check_rga_chain.py check_npu_pipeline.py check_npu_preprocess.py check_tensor_io.py check_tensor_image.py \
    check_rknn_repeat.py patch_ive_lk_runtime.py run_with_ive_runtime.py; do
    cp -f "${ROOT_DIR}/scripts/${item}" "${PY_STAGE}/scripts/"
done
if [[ "${VISIONG_ENABLE_GUI}" == "ON" ]]; then
    cp -f "${ROOT_DIR}"/examples/{gui_simple,gui_input,gui_widgets,gui_vision}.py "${PY_STAGE}/examples/"
    if [[ "${VISIONG_ENABLE_NPU}" == "ON" ]]; then
        cp -f "${ROOT_DIR}"/examples/{gui_inference,gui_npu,media_touch}.py "${PY_STAGE}/examples/"
    fi
fi
if [[ "${VISIONG_ENABLE_NPU}" == "ON" ]]; then
    cp -f "${ROOT_DIR}"/examples/{yolo11_pose,yolo11_seg,npu_clock,media_pose}.py "${PY_STAGE}/examples/"
fi
cp -f "${ROOT_DIR}/examples/hdr_flip.py" "${PY_STAGE}/examples/"
if [[ "${VISIONG_ENABLE_IVE}" == "ON" ]]; then
    cp -f "${ROOT_DIR}/examples/ive_lk_tracker.py" "${PY_STAGE}/examples/"
fi
if [[ "${VISIONG_ENABLE_IVE}" == "ON" && "${VISIONG_ENABLE_NPU}" == "ON" ]]; then
    cp -f "${ROOT_DIR}/examples/usb_inference_pipeline.py" "${PY_STAGE}/examples/"
    cp -f "${ROOT_DIR}/examples/isp_ive_npu.cpp" "${CPP_STAGE}/examples/"
fi
cp -f "${VISIONG_HW_KO}" "${PY_STAGE}/visiong_hw.ko"
cp -f "${VISIONG_HW_KO}" "${CPP_STAGE}/drivers/visiong_hw/visiong_hw.ko"
write_component_manifest "${PY_STAGE}" "${VISIONG_ENABLE_IVE}" "${VISIONG_ENABLE_NPU}" "${VISIONG_ENABLE_GUI}"

rm -f "${OUT_DIR}/${CPP_ZIP_NAME}" "${OUT_DIR}/${PY_ZIP_NAME}"
(
    cd "${CPP_STAGE}"
    zip -qr "${OUT_DIR}/${CPP_ZIP_NAME}" .
)
(
    cd "${PY_STAGE}"
    zip -qr "${OUT_DIR}/${PY_ZIP_NAME}" .
)

rm -rf "${TMP_DIR}"

echo "Created: ${OUT_DIR}/${CPP_ZIP_NAME}"
echo "Created: ${OUT_DIR}/${PY_ZIP_NAME}"
