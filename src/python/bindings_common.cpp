// SPDX-License-Identifier: LGPL-3.0-or-later
#include "internal/bindings_common.h"
#include "visiong/core/BufferStateMachine.h"
#include "core/internal/rga_utils.h"
#include "core/internal/pixel_layout.h"
#include "visiong/common/pixel_format.h"

py::bytes get_image_buffer_bytes(const ImageBuffer& img) {
    if (!img.is_valid()) return py::bytes("");
    const int bpp = get_bpp_for_format(img.format);
    const visiong::PixelLayout in(img.width, img.height, bpp, img.w_stride, img.h_stride, img.get_size());
    const visiong::PixelLayout out(img.width, img.height, bpp, img.width, img.height, PY_SSIZE_T_MAX);
    // Allocate the Python result just once. No intermediate string and no
    // memset of a frame-sized temporary. Keep the allocation alive across GIL release.
    const auto storage = img.retain_storage();
    visiong::bufstate::prepare_cpu_read(img);
    PyObject* raw = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(out.compact_bytes));
    if (!raw) throw py::error_already_set();
    auto bytes = py::reinterpret_steal<py::bytes>(raw);
    auto* dest = PyBytes_AS_STRING(raw);
    {
        py::gil_scoped_release release;
        visiong::copy_pixels(dest, out, storage.get(), in);
    }
    return bytes;
}

// Retain the actual backing allocation, including a cached conversion or
// frame lease. The Python ImageBuffer itself may change format during drawing.
py::object image_storage_owner(const ImageBuffer& img) {
    using Pin = std::shared_ptr<void>;
    auto pin = std::make_unique<Pin>(img.retain_storage());
    if (!pin->get() || !pin->use_count())
        throw std::runtime_error("Cannot retain non-owning image storage");
    py::capsule holder(pin.get(), [](void* ptr) { delete static_cast<Pin*>(ptr); });
    pin.release();
    return holder;
}

namespace {
py::array readonly_u8(const py::object& owner, const unsigned char* data,
                      std::vector<ssize_t> shape, std::vector<ssize_t> strides) {
    py::array view(py::dtype::of<unsigned char>(), shape, strides, data, owner);
    view.attr("setflags")(py::bool_(false));
    return view;
}
}  // namespace

py::array image_luma_view(const ImageBuffer& img) {
    if (!img.is_valid() || (!visiong::is_yuv420sp_format(img.format) && img.format != kGray8))
        throw py::value_error("luma_view requires GRAY8, NV12 or NV21");
    const visiong::PixelLayout layout(img.width, img.height, 8, img.w_stride, img.h_stride, img.get_size());
    visiong::bufstate::prepare_cpu_read(img);
    auto owner = image_storage_owner(img);
    return readonly_u8(owner, static_cast<const unsigned char*>(img.get_data()),
                       {img.height, img.width}, {static_cast<ssize_t>(layout.pitch), 1});
}

py::array image_rgb565_view(const ImageBuffer& img) {
    if (!img.is_valid() || img.format != RK_FMT_RGB565)
        throw py::value_error("rgb565_view requires RGB565");
    const visiong::PixelLayout layout(img.width, img.height, 16, img.w_stride, img.h_stride, img.get_size());
    visiong::bufstate::prepare_cpu_read(img);
    const std::vector<ssize_t> shape{img.height, img.width};
    const std::vector<ssize_t> strides{static_cast<ssize_t>(layout.pitch), 2};
    py::array view(py::dtype::of<uint16_t>(), shape, strides, img.get_data(), image_storage_owner(img));
    view.attr("setflags")(py::bool_(false));
    return view;
}

py::tuple image_yuv_planes(const ImageBuffer& img) {
    if (!img.is_valid() || !visiong::is_yuv420sp_format(img.format))
        throw py::value_error("yuv_planes requires NV12 or NV21");
    const visiong::PixelLayout layout(img.width, img.height, 12, img.w_stride, img.h_stride, img.get_size());
    visiong::bufstate::prepare_cpu_read(img);
    auto owner = image_storage_owner(img);
    const auto* data = static_cast<const unsigned char*>(img.get_data());
    return py::make_tuple(readonly_u8(owner, data, {img.height, img.width}, {img.w_stride, 1}),
                          readonly_u8(owner, data + layout.chroma_offset,
                                      {img.height / 2, img.width / 2, 2}, {img.w_stride, 2, 1}));
}

py::array make_image_buffer_numpy_view(ImageBuffer& img) {
    if (!img.is_valid()) {
        throw std::runtime_error("Cannot create a NumPy view from an invalid ImageBuffer.");
    }

    const ImageBuffer* storage = &img;
    std::vector<ssize_t> shape;
    std::vector<ssize_t> strides;
    py::dtype dtype = py::dtype::of<unsigned char>();

    if (img.format == visiong::kS8C1Format || img.format == visiong::kS16C1Format || img.format == visiong::kU16C1Format ||
        img.format == visiong::kU64C1Format) {
        visiong::bufstate::prepare_cpu_read(img);
        const ssize_t itemsize = get_bpp_for_format(img.format) / 8;
        shape = {img.height, img.width};
        strides = {img.w_stride * itemsize, itemsize};
        if (img.format == visiong::kS8C1Format) dtype = py::dtype::of<int8_t>();
        else if (img.format == visiong::kS16C1Format) dtype = py::dtype::of<int16_t>();
        else if (img.format == visiong::kU16C1Format) dtype = py::dtype::of<uint16_t>();
        else dtype = py::dtype::of<uint64_t>();
    } else if (img.format == visiong::kHsv888Format) {
        visiong::bufstate::prepare_cpu_read(img);
        shape = {img.height, img.width, 3};
        strides = {img.w_stride * 3, 3, 1};
    } else if (img.format == kGray8) {
        const ImageBuffer& gray_img = img.get_gray_version();
        visiong::bufstate::prepare_cpu_read(gray_img);
        storage = &gray_img;
        shape = { static_cast<ssize_t>(gray_img.height), static_cast<ssize_t>(gray_img.width) };
        strides = { static_cast<ssize_t>(gray_img.w_stride), static_cast<ssize_t>(1) };
    } else {
        const ImageBuffer& bgr_img = img.get_bgr_version();
        visiong::bufstate::prepare_cpu_read(bgr_img);
        storage = &bgr_img;
        shape = { static_cast<ssize_t>(bgr_img.height), static_cast<ssize_t>(bgr_img.width), static_cast<ssize_t>(3) };
        strides = { static_cast<ssize_t>(bgr_img.w_stride * 3), static_cast<ssize_t>(3), static_cast<ssize_t>(1) };
    }

    py::object base = image_storage_owner(*storage);
    py::array arr(dtype,
                  shape,
                  strides,
                  static_cast<const unsigned char*>(storage->get_data()),
                  base);
    // Expose ImageBuffer -> NumPy views as read-only. Mutating these views would / Expose 图像缓冲区 -> NumPy 视图 作为 read-only. Mutating 这些 视图 would
    // bypass the BufferStateMachine CPU-write boundary accounting and make the
    // Python-visible semantics differ from the documentation.
    // 将 ImageBuffer -> NumPy 视图保持为只读；若允许就地修改，会绕过
    // BufferStateMachine 的 CPU 写边界统计，并破坏文档声明的语义。
    arr.attr("setflags")(py::bool_(false));
    return arr;
}

namespace {

std::string normalize_token(const std::string& value) {
    return visiong::to_lower_copy(value);
}

bool is_h264_alias(const std::string& codec) {
    return codec == "h264" || codec == "264";
}

bool is_h265_alias(const std::string& codec) {
    return codec == "h265" || codec == "265" || codec == "hevc";
}

}  // namespace

DisplayFB::Mode parse_displayfb_mode(const std::string& mode_str) {
    const std::string mode = normalize_token(mode_str);
    if (mode == "low") {
        return DisplayFB::Mode::LOW_REFRESH;
    }
    if (mode == "high") {
        return DisplayFB::Mode::HIGH_REFRESH;
    }
    throw std::invalid_argument("Invalid mode string. Use 'low' or 'high'.");
}

#if VISIONG_WITH_NPU
ModelType parse_model_type(const std::string& model_type_str) {
    const std::string model_type = normalize_token(model_type_str);
    if (model_type == "yolov5") {
        return ModelType::YOLOV5;
    }
    if (model_type == "retinaface") {
        return ModelType::RETINAFACE;
    }
    if (model_type == "facenet") {
        return ModelType::FACENET;
    }
    if (model_type == "yolo26") {
        return ModelType::YOLO26;
    }
    if (model_type == "yolo11") {
        return ModelType::YOLO11;
    }
    if (model_type == "yolo11_seg" || model_type == "yolo11-seg") {
        return ModelType::YOLO11_SEG;
    }
    if (model_type == "yolo11_pose" || model_type == "yolo11-pose") {
        return ModelType::YOLO11_POSE;
    }
    if (model_type == "lprnet") {
        return ModelType::LPRNET;
    }
    if (model_type == "mlsd" || model_type == "m-lsd") {
        return ModelType::MLSD;
    }
    throw std::invalid_argument(
        "Unsupported model_type: '" + model_type_str +
        "'. Use 'yolov5', 'retinaface', 'facenet', 'yolo26', 'yolo11', 'yolo11_seg', 'yolo11_pose', 'lprnet', or 'mlsd'.");
}
#endif

DisplayRTSP::Codec parse_rtsp_codec(const std::string& codec_str) {
    const std::string codec = normalize_token(codec_str);
    if (is_h264_alias(codec)) {
        return DisplayRTSP::Codec::H264;
    }
    if (is_h265_alias(codec)) {
        return DisplayRTSP::Codec::H265;
    }
    throw std::invalid_argument("Invalid codec. Use 'h264' or 'h265'.");
}

DisplayRTSP::RcMode parse_rtsp_rc_mode(const std::string& rc_mode_str) {
    const std::string rc_mode = normalize_token(rc_mode_str);
    if (rc_mode == "cbr") {
        return DisplayRTSP::RcMode::CBR;
    }
    if (rc_mode == "vbr") {
        return DisplayRTSP::RcMode::VBR;
    }
    throw std::invalid_argument("Invalid rc_mode. Use 'cbr' or 'vbr'.");
}

MppRecorder::Codec parse_mpp_codec(const std::string& codec_str) {
    const std::string codec = normalize_token(codec_str);
    if (is_h264_alias(codec)) {
        return MppRecorder::Codec::H264;
    }
    if (is_h265_alias(codec)) {
        return MppRecorder::Codec::H265;
    }
    throw std::invalid_argument("Invalid codec. Use 'h264' or 'h265'.");
}

MppRecorder::Container parse_mpp_container(const std::string& container_str) {
    const std::string container = normalize_token(container_str);
    if (container == "mp4") {
        return MppRecorder::Container::MP4;
    }
    if (container == "annexb" || container == "raw" || container == "h264" || container == "h265") {
        return MppRecorder::Container::ANNEXB;
    }
    throw std::invalid_argument("Invalid container. Use 'mp4' or 'annexb'.");
}

DisplayHTTPFLV::Codec parse_httpflv_codec(const std::string& codec_str) {
    const std::string codec = normalize_token(codec_str);
    if (is_h264_alias(codec)) {
        return DisplayHTTPFLV::Codec::H264;
    }
    if (is_h265_alias(codec)) {
        return DisplayHTTPFLV::Codec::H265;
    }
    throw std::invalid_argument("Invalid codec. Use 'h264' or 'h265'.");
}

DisplayHTTPFLV::RcMode parse_httpflv_rc_mode(const std::string& rc_mode_str) {
    const std::string rc_mode = normalize_token(rc_mode_str);
    if (rc_mode == "cbr") {
        return DisplayHTTPFLV::RcMode::CBR;
    }
    if (rc_mode == "vbr") {
        return DisplayHTTPFLV::RcMode::VBR;
    }
    throw std::invalid_argument("Invalid rc_mode. Use 'cbr' or 'vbr'.");
}

