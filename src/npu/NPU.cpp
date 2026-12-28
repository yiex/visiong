// SPDX-License-Identifier: LGPL-3.0-or-later
#include "visiong/npu/NPU.h"
#include "npu/internal/npu_common.h"
#include "visiong/core/ImageBuffer.h"
#include "visiong/core/BufferStateMachine.h"
#include "visiong/core/RgaHelper.h"
#include "core/internal/rga_utils.h"
#include "core/internal/rga_source.h"
#include "core/internal/pixel_layout.h"
#include "internal/letterbox.h"
#include "internal/yolo11_split.h"
#include "internal/rknn_model_utils.h"
#include <chrono>
#include "im2d.h"
#include "internal/models/yolov5.h"
#include "internal/models/yolo11.h"
#include "internal/models/yolo26.h"
#include "internal/models/yolo11_seg.h"
#include "internal/models/yolo11_pose.h"
#include "internal/models/retinaface.h"
#include "internal/models/facenet.h"
#include "internal/models/lprnet.h"
#include "internal/models/mlsd.h"
#include "internal/rknn_model_utils.h"
#include "visiong/common/pixel_format.h"
#include "common/internal/string_utils.h"
#include "core/internal/logger.h"
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace {

bool ensure_dma_cache(std::unique_ptr<RgaDmaBuffer>* cache, int width, int height, int format) {
    if (cache == nullptr) {
        return false;
    }
    if (!*cache || (*cache)->get_width() != width || (*cache)->get_height() != height ||
        (*cache)->get_mpi_format() != format) {
        *cache = std::make_unique<RgaDmaBuffer>(width, height, format);
    }
    return true;
}

PIXEL_FORMAT_E parse_model_input_format(const std::string& model_format) {
    const std::string normalized = visiong::to_lower_copy(model_format);
    if (normalized.empty() || normalized == "bgr") {
        return RK_FMT_BGR888;
    }
    if (normalized == "rgb") {
        return RK_FMT_RGB888;
    }
    throw std::invalid_argument("model_format must be 'rgb' or 'bgr'.");
}

bool normalize_roi(const std::tuple<int, int, int, int>& roi,
                   int image_width,
                   int image_height,
                   int& roi_x,
                   int& roi_y,
                   int& roi_w,
                   int& roi_h) {
    roi_x = std::get<0>(roi);
    roi_y = std::get<1>(roi);
    roi_w = std::get<2>(roi);
    roi_h = std::get<3>(roi);

    if (roi_w <= 0 || roi_h <= 0) {
        roi_x = 0;
        roi_y = 0;
        roi_w = 0;
        roi_h = 0;
        return false;
    }

    roi_x = std::max(0, std::min(roi_x, image_width - 1));
    roi_y = std::max(0, std::min(roi_y, image_height - 1));
    roi_w = std::max(1, std::min(roi_w, image_width - roi_x));
    roi_h = std::max(1, std::min(roi_h, image_height - roi_y));
    return true;
}

int clamp_to_image_edge(int value, int max_edge) {
    return std::max(0, std::min(value, max_edge));
}

std::string detection_label(ModelType model_type, int class_id, const YoloV5PostProcessCtx* yolov5_ctx,
                            const Yolo11PostProcessCtx* yolo11_ctx,
                            const Yolo11SegPostProcessCtx* yolo11_seg_ctx,
                            const Yolo11PosePostProcessCtx* yolo11_pose_ctx,
                            const Yolo26PostProcessCtx* yolo26_ctx) {
    switch (model_type) {
        case ModelType::YOLO26:
            return coco_cls_to_name_yolo26(yolo26_ctx, class_id);
        case ModelType::YOLO11:
            return coco_cls_to_name_yolo11(yolo11_ctx, class_id);
        case ModelType::YOLO11_SEG:
            return coco_cls_to_name_yolo11_seg(yolo11_seg_ctx, class_id);
        case ModelType::YOLO11_POSE:
            return coco_cls_to_name_yolo11_pose(yolo11_pose_ctx, class_id);
        case ModelType::YOLOV5:
            return coco_cls_to_name(yolov5_ctx, class_id);
        case ModelType::RETINAFACE:
            return "face";
        default:
            return "unknown";
    }
}

int init_model_dispatch(ModelType model_type, const std::string& model_path, rknn_app_context_t* app_ctx) {
    switch (model_type) {
        case ModelType::YOLOV5:
            return init_yolov5_model(model_path.c_str(), app_ctx);
        case ModelType::RETINAFACE:
            return init_retinaface_model(model_path.c_str(), app_ctx);
        case ModelType::FACENET:
            return init_facenet_model(model_path.c_str(), app_ctx);
        case ModelType::YOLO11:
            return init_yolo11_model(model_path.c_str(), app_ctx);
        case ModelType::YOLO26:
            return init_yolo26_model(model_path.c_str(), app_ctx);
        case ModelType::YOLO11_SEG:
            return init_yolo11_seg_model(model_path.c_str(), app_ctx);
        case ModelType::YOLO11_POSE:
            return init_yolo11_pose_model(model_path.c_str(), app_ctx);
        case ModelType::LPRNET:
            return init_lprnet_model(model_path.c_str(), app_ctx);
        case ModelType::MLSD:
            return init_mlsd_model(model_path.c_str(), app_ctx);
        default:
            throw std::invalid_argument("Unknown model type.");
    }
}

int init_postprocess_dispatch(ModelType model_type,
                              const std::string& label_path,
                              float box_thresh,
                              float nms_thresh,
                              rknn_app_context_t* app_ctx,
                              YoloV5PostProcessCtx** yolov5_ctx,
                              Yolo11PostProcessCtx** yolo11_ctx,
                              Yolo11SegPostProcessCtx** yolo11_seg_ctx,
                              Yolo11PosePostProcessCtx** yolo11_pose_ctx,
                              Yolo26PostProcessCtx** yolo26_ctx) {
    if (yolov5_ctx) {
        *yolov5_ctx = nullptr;
    }
    if (yolo11_ctx) {
        *yolo11_ctx = nullptr;
    }
    if (yolo11_seg_ctx) {
        *yolo11_seg_ctx = nullptr;
    }
    if (yolo11_pose_ctx) {
        *yolo11_pose_ctx = nullptr;
    }

    if (yolo26_ctx) *yolo26_ctx = nullptr;
    const char* label_cstr = label_path.empty() ? nullptr : label_path.c_str();
    switch (model_type) {
        case ModelType::YOLOV5: {
            const int num_classes = get_yolov5_model_num_classes(app_ctx);
            YoloV5PostProcessCtx* ctx =
                create_yolov5_post_process_ctx(label_cstr, box_thresh, nms_thresh, num_classes);
            if (!ctx) {
                return -1;
            }
            if (yolov5_ctx) {
                *yolov5_ctx = ctx;
            }
            return 0;
        }
        case ModelType::YOLO26: {
            auto* ctx = create_yolo26_post_process_ctx(app_ctx, label_cstr, box_thresh);
            if (ctx == nullptr || yolo26_ctx == nullptr) {
                destroy_yolo26_post_process_ctx(ctx);
                return -1;
            }
            *yolo26_ctx = ctx;
            return 0;
        }
        case ModelType::YOLO11: {
            const int num_classes = get_yolo11_model_num_classes(app_ctx);
            Yolo11PostProcessCtx* ctx =
                create_yolo11_post_process_ctx(label_cstr, box_thresh, nms_thresh, num_classes);
            if (!ctx) {
                return -1;
            }
            if (yolo11_ctx) {
                *yolo11_ctx = ctx;
            }
            return 0;
        }
        case ModelType::YOLO11_SEG: {
            // YOLO11-seg can export either decoded boxes or raw DFL logits. Class count is ambiguous / YOLO11-seg 既可能导出解码后的框，也可能导出原始 DFL logits。类别数在这种情况下会变得不明确
            // from tensor shape alone in raw mode, so do not enforce model-side class count here.
            const int num_classes = -1;
            Yolo11SegPostProcessCtx* ctx =
                create_yolo11_seg_post_process_ctx(label_cstr, box_thresh, nms_thresh, num_classes);
            if (!ctx) {
                return -1;
            }
            if (yolo11_seg_ctx) {
                *yolo11_seg_ctx = ctx;
            }
            return 0;
        }
        case ModelType::YOLO11_POSE: {
            const int num_classes = get_yolo11_pose_model_num_classes(app_ctx);
            Yolo11PosePostProcessCtx* ctx =
                create_yolo11_pose_post_process_ctx(label_cstr, box_thresh, nms_thresh, num_classes);
            if (!ctx) {
                return -1;
            }
            if (yolo11_pose_ctx) {
                *yolo11_pose_ctx = ctx;
            }
            return 0;
        }
        default:
            return 0;
    }
}

int release_model_dispatch(ModelType model_type, rknn_app_context_t* app_ctx) {
    switch (model_type) {
        case ModelType::YOLOV5:
            return release_yolov5_model(app_ctx);
        case ModelType::RETINAFACE:
            return release_retinaface_model(app_ctx);
        case ModelType::FACENET:
            return release_facenet_model(app_ctx);
        case ModelType::YOLO11:
            return release_yolo11_model(app_ctx);
        case ModelType::YOLO26:
            return release_yolo26_model(app_ctx);
        case ModelType::YOLO11_SEG:
            return release_yolo11_seg_model(app_ctx);
        case ModelType::YOLO11_POSE:
            return release_yolo11_pose_model(app_ctx);
        case ModelType::LPRNET:
            return release_lprnet_model(app_ctx);
        case ModelType::MLSD:
            return release_mlsd_model(app_ctx);
        default:
            return -1;
    }
}

void deinit_postprocess_dispatch(ModelType model_type, YoloV5PostProcessCtx*& yolov5_ctx,
                                 Yolo11PostProcessCtx*& yolo11_ctx,
                                 Yolo11SegPostProcessCtx*& yolo11_seg_ctx,
                                 Yolo11PosePostProcessCtx*& yolo11_pose_ctx,
                                 Yolo26PostProcessCtx*& yolo26_ctx) {
    switch (model_type) {
        case ModelType::YOLOV5:
            destroy_yolov5_post_process_ctx(yolov5_ctx);
            yolov5_ctx = nullptr;
            break;
        case ModelType::YOLO26:
            destroy_yolo26_post_process_ctx(yolo26_ctx);
            yolo26_ctx = nullptr;
            break;
        case ModelType::YOLO11:
            destroy_yolo11_post_process_ctx(yolo11_ctx);
            yolo11_ctx = nullptr;
            break;
        case ModelType::YOLO11_SEG:
            destroy_yolo11_seg_post_process_ctx(yolo11_seg_ctx);
            yolo11_seg_ctx = nullptr;
            break;
        case ModelType::YOLO11_POSE:
            destroy_yolo11_pose_post_process_ctx(yolo11_pose_ctx);
            yolo11_pose_ctx = nullptr;
            break;
        default:
            break;
    }
}

void run_detection_dispatch(ModelType model_type,
                            rknn_app_context_t* app_ctx,
                            const YoloV5PostProcessCtx* yolov5_ctx,
                            const Yolo11PostProcessCtx* yolo11_ctx,
                            const Yolo11SegPostProcessCtx* yolo11_seg_ctx,
                            const Yolo11PosePostProcessCtx* yolo11_pose_ctx,
                            Yolo26PostProcessCtx* yolo26_ctx,
                            float scale,
                            int pad_x,
                            int pad_y,
                            object_detect_result_list* od_results) {
    switch (model_type) {
        case ModelType::YOLOV5:
            if (inference_yolov5_model(app_ctx, yolov5_ctx, od_results) != 0) {
                throw std::runtime_error("YOLOv5 inference failed.");
            }
            return;
        case ModelType::RETINAFACE:
            if (inference_retinaface_model(app_ctx, od_results) != 0) {
                throw std::runtime_error("RetinaFace inference failed.");
            }
            return;
        case ModelType::YOLO26:
            if (inference_yolo26_model(app_ctx, yolo26_ctx, scale, pad_x, pad_y, od_results) != 0) {
                throw std::runtime_error("YOLO26 inference failed.");
            }
            return;
        case ModelType::YOLO11:
            if (inference_yolo11_model(app_ctx, yolo11_ctx, scale, pad_x, pad_y, od_results) != 0) {
                throw std::runtime_error("YOLOv11 inference failed.");
            }
            return;
        case ModelType::YOLO11_SEG:
            if (inference_yolo11_seg_model(app_ctx, yolo11_seg_ctx, scale, pad_x, pad_y, od_results) != 0) {
                throw std::runtime_error("YOLO11-seg inference failed.");
            }
            return;
        case ModelType::YOLO11_POSE:
            if (inference_yolo11_pose_model(app_ctx, yolo11_pose_ctx, od_results) != 0) {
                throw std::runtime_error("YOLO11-pose inference failed.");
            }
            return;
        default:
            throw std::runtime_error("NPU::inference supports only YOLOV5/YOLO26/YOLO11/YOLO11_SEG/YOLO11_POSE/RETINAFACE. Use infer_lines() for MLSD.");
    }
}

std::pair<int, int> resolve_npu_input_strides(const rknn_app_context_t& app_ctx, int model_w, int model_h) {
    int w_stride = app_ctx.input_attrs[0].w_stride;
    int h_stride = app_ctx.input_attrs[0].h_stride;
    if (w_stride <= 0) {
        w_stride = model_w;
    }
    if (h_stride <= 0) {
        h_stride = model_h;
    }
    return {w_stride, h_stride};
}

size_t required_npu_input_bytes(const rknn_app_context_t& app_ctx, int dst_w_stride, int dst_h_stride) {
    return static_cast<size_t>(dst_h_stride) *
           static_cast<size_t>(dst_w_stride) *
           static_cast<size_t>(app_ctx.model_channel);
}

void validate_mlsd_input_meta(const rknn_app_context_t* app_ctx, int dst_w_stride, int dst_h_stride) {
    if (app_ctx == nullptr || app_ctx->input_mems[0] == nullptr || app_ctx->input_attrs == nullptr) {
        throw std::runtime_error("MLSD input tensor is not initialized.");
    }
    if (app_ctx->model_channel != 3 && app_ctx->model_channel != 4) {
        throw std::runtime_error("MLSD model requires a 3-channel RGB/BGR or 4-channel RGB/BGR/A input tensor.");
    }
    const size_t required = required_npu_input_bytes(*app_ctx, dst_w_stride, dst_h_stride);
    if (static_cast<size_t>(app_ctx->input_mems[0]->size) < required) {
        throw std::runtime_error("MLSD input tensor buffer is smaller than expected.");
    }
}

void mark_mlsd_cpu_input_ready(rknn_app_context_t* app_ctx) {
    const auto npu_input_view = visiong::bufstate::make_dma_view(
        app_ctx->input_mems[0]->fd,
        app_ctx->input_mems[0]->virt_addr,
        app_ctx->input_mems[0]->size);
    visiong::bufstate::mark_cpu_write(npu_input_view);
    visiong::bufstate::prepare_device_read(npu_input_view, visiong::bufstate::BufferOwner::NPU);
}

void pack_rgb_pixels_to_mlsd_input(const uint8_t* src_base,
                                   int src_width,
                                   int src_height,
                                   int src_w_stride,
                                   rknn_app_context_t* app_ctx) {
    if (app_ctx == nullptr) {
        throw std::runtime_error("MLSD input tensor is not initialized.");
    }
    if (src_base == nullptr) {
        throw std::runtime_error("MLSD input source buffer is null.");
    }
    const auto [npu_w_stride, npu_h_stride] =
        resolve_npu_input_strides(*app_ctx, app_ctx->model_width, app_ctx->model_height);
    const int dst_channels = app_ctx->model_channel;
    const int dst_w_stride = std::max(app_ctx->model_width, npu_w_stride);
    const int dst_h_stride = std::max(app_ctx->model_height, npu_h_stride);
    validate_mlsd_input_meta(app_ctx, dst_w_stride, dst_h_stride);

    const int copy_rows = std::min(app_ctx->model_height, src_height);
    const int copy_cols = std::min(app_ctx->model_width, src_width);
    auto* dst_base = static_cast<uint8_t*>(app_ctx->input_mems[0]->virt_addr);
    if (dst_base == nullptr) {
        throw std::runtime_error("MLSD input buffer is null.");
    }

    const bool has_padding = (copy_rows < dst_h_stride) || (copy_cols < dst_w_stride);
    if (has_padding) {
        std::memset(dst_base, 0, required_npu_input_bytes(*app_ctx, dst_w_stride, dst_h_stride));
    }

    if (dst_channels == 3 && src_w_stride == copy_cols && dst_w_stride == copy_cols) {
        std::memcpy(dst_base, src_base, static_cast<size_t>(copy_rows) * copy_cols * 3U);
        mark_mlsd_cpu_input_ready(app_ctx);
        return;
    }

    for (int y = 0; y < copy_rows; ++y) {
        const uint8_t* src = src_base + static_cast<size_t>(y) * src_w_stride * 3U;
        uint8_t* dst = dst_base + static_cast<size_t>(y) * dst_w_stride * static_cast<size_t>(dst_channels);
        if (dst_channels == 3) {
            std::memcpy(dst, src, static_cast<size_t>(copy_cols) * 3U);
            continue;
        }
        int x = 0;
        constexpr uint8_t kAlpha = 1;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        const uint8x16_t alpha = vdupq_n_u8(kAlpha);
        for (; x + 15 < copy_cols; x += 16) {
            const uint8x16x3_t rgb = vld3q_u8(src + static_cast<size_t>(x) * 3U);
            uint8x16x4_t rgba;
            rgba.val[0] = rgb.val[0];
            rgba.val[1] = rgb.val[1];
            rgba.val[2] = rgb.val[2];
            rgba.val[3] = alpha;
            vst4q_u8(dst + static_cast<size_t>(x) * 4U, rgba);
        }
#endif
        for (; x < copy_cols; ++x) {
            const uint8_t* s = src + static_cast<size_t>(x) * 3U;
            uint8_t* d = dst + static_cast<size_t>(x) * 4U;
            d[0] = s[0];
            d[1] = s[1];
            d[2] = s[2];
            d[3] = kAlpha;
        }
    }

    mark_mlsd_cpu_input_ready(app_ctx);
}

void pack_rgb_to_mlsd_rgba_input(const ImageBuffer& rgb_img, rknn_app_context_t* app_ctx) {
    if (rgb_img.format != RK_FMT_RGB888 && rgb_img.format != RK_FMT_BGR888) {
        throw std::invalid_argument("MLSD preprocessing requires RGB888/BGR888 input.");
    }
    visiong::bufstate::prepare_cpu_read(rgb_img);
    pack_rgb_pixels_to_mlsd_input(static_cast<const uint8_t*>(rgb_img.get_data()),
                                  rgb_img.width,
                                  rgb_img.height,
                                  rgb_img.w_stride,
                                  app_ctx);
}

bool rga_resize_convert_to_dma(const ImageBuffer& src_image, RgaDmaBuffer& dst_dma) {
    try {
        const visiong::RgaSource src_dma_ctx(src_image);
        if (src_dma_ctx.current == nullptr) {
            return false;
        }
        visiong::bufstate::prepare_device_read(*src_dma_ctx.current, visiong::bufstate::BufferOwner::RGA);
        visiong::bufstate::prepare_device_write(dst_dma,
                                                visiong::bufstate::BufferOwner::RGA,
                                                visiong::bufstate::AccessIntent::Overwrite);
        const im_rect src_rect = {0, 0, src_dma_ctx.current->get_width(), src_dma_ctx.current->get_height()};
        const im_rect dst_rect = {0, 0, dst_dma.get_width(), dst_dma.get_height()};
        const auto target = rga_rgb_target(dst_dma.get_buffer(), src_image.full_range_yuv());
        if (improcess(src_dma_ctx.current->get_buffer(), target, {}, src_rect, dst_rect, {}, IM_SYNC) !=
            IM_STATUS_SUCCESS) {
            return false;
        }
        visiong::bufstate::mark_device_write(dst_dma, visiong::bufstate::BufferOwner::RGA);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool try_prepare_mlsd_input_fast(const ImageBuffer& img_buf,
                                 PIXEL_FORMAT_E target_format,
                                 rknn_app_context_t* app_ctx,
                                 std::unique_ptr<RgaDmaBuffer>* scratch_rgb_dma) {
    if (app_ctx == nullptr || app_ctx->input_mems[0] == nullptr) {
        return false;
    }
    if (target_format != RK_FMT_RGB888 && target_format != RK_FMT_BGR888) {
        return false;
    }

    const auto [npu_w_stride, npu_h_stride] =
        resolve_npu_input_strides(*app_ctx, app_ctx->model_width, app_ctx->model_height);
    const int dst_w_stride = std::max(app_ctx->model_width, npu_w_stride);
    const int dst_h_stride = std::max(app_ctx->model_height, npu_h_stride);
    validate_mlsd_input_meta(app_ctx, dst_w_stride, dst_h_stride);

    const bool exact_rgb_input = img_buf.format == target_format &&
                                 img_buf.width == app_ctx->model_width &&
                                 img_buf.height == app_ctx->model_height;
    if (exact_rgb_input && (app_ctx->model_channel == 4 || !img_buf.is_zero_copy())) {
        pack_rgb_to_mlsd_rgba_input(img_buf, app_ctx);
        return true;
    }

    if (app_ctx->model_channel == 3) {
        RgaDmaBuffer npu_input_wrapper(
            app_ctx->input_mems[0]->fd,
            app_ctx->input_mems[0]->virt_addr,
            app_ctx->input_mems[0]->size,
            app_ctx->model_width,
            app_ctx->model_height,
            static_cast<int>(target_format),
            dst_w_stride,
            dst_h_stride);
        if (!rga_resize_convert_to_dma(img_buf, npu_input_wrapper)) {
            return false;
        }
        visiong::bufstate::prepare_device_read(npu_input_wrapper, visiong::bufstate::BufferOwner::NPU);
        return true;
    }

    if (app_ctx->model_channel == 4 && scratch_rgb_dma != nullptr) {
        if (!ensure_dma_cache(scratch_rgb_dma,
                              app_ctx->model_width,
                              app_ctx->model_height,
                              static_cast<int>(target_format))) {
            return false;
        }
        if (!rga_resize_convert_to_dma(img_buf, **scratch_rgb_dma)) {
            return false;
        }
        visiong::bufstate::prepare_cpu_read(**scratch_rgb_dma);
        pack_rgb_pixels_to_mlsd_input(static_cast<const uint8_t*>((*scratch_rgb_dma)->get_vir_addr()),
                                      (*scratch_rgb_dma)->get_width(),
                                      (*scratch_rgb_dma)->get_height(),
                                      (*scratch_rgb_dma)->get_wstride(),
                                      app_ctx);
        return true;
    }

    return false;
}
}  // namespace

// The tensor belongs to RKNN. Release its RGA import before destroying the
// runtime. The mutex in NPU serializes this state, preparation and inference.
struct NPUPreprocessState {
    std::unique_ptr<visiong::npu::split11::Decoder> split;
    std::unique_ptr<object_detect_result_list> legacy;
    std::unique_ptr<RgaDmaBuffer> tensor;
    std::shared_ptr<RgaDmaBuffer> upload;
    NPUPreprocessInfo info;
    bool valid = false;

    void bind(const rknn_app_context_t& app, PIXEL_FORMAT_E format) {
        if (tensor && tensor->get_mpi_format() == static_cast<int>(format)) return;
        valid = false;
        tensor.reset();
        const auto* mem = app.input_mems[0];
        if (!mem || !app.input_attrs || mem->fd < 0 || app.model_channel != 3 ||
            app.input_attrs[0].type != RKNN_TENSOR_UINT8 || app.input_attrs[0].fmt != RKNN_TENSOR_NHWC)
            throw std::invalid_argument("Detection requires a three-channel NHWC uint8 DMA input");
        const auto [ws, hs] = resolve_npu_input_strides(app, app.model_width, app.model_height);
        const visiong::PixelLayout layout(app.model_width, app.model_height, 24, ws, hs, mem->size);
        tensor = std::make_unique<RgaDmaBuffer>(mem->fd, mem->virt_addr, mem->size,
                                                app.model_width, app.model_height, format, ws, hs);
    }

    void prepare(const ImageBuffer& image, const im_rect& roi, const visiong::Letterbox& box,
                 PIXEL_FORMAT_E format, uint32_t padding, std::unique_ptr<RgaDmaBuffer>& scratch) {
        using namespace visiong::bufstate;
        const visiong::RgaSource source(image, &upload);
        const auto& src = *source.current;
        const auto in = src.get_buffer();
        const auto out = tensor->get_buffer();
        const bool full = box.covers(out.width, out.height);
        const bool fill = !full && (!valid || info.destination != box.rect());
        // Never reuse padding after a failed preparation or changed tensor.
        valid = false;
        info = {};
        const im_rect dst_rect = {box.x, box.y, box.w, box.h};
        const bool yuv = image.format == RK_FMT_YUV420SP || image.format == RK_FMT_YUV420SP_VU;
        const bool odd = ((roi.x | roi.y | roi.width | roi.height) & 1) != 0;
        prepare_device_read(src, BufferOwner::RGA);
        prepare_device_write(*tensor, BufferOwner::RGA,
                             full || fill ? AccessIntent::Overwrite : AccessIntent::ReadModifyWrite);
        if (fill) {
            const im_rect area = {0, 0, out.width, out.height};
            const uint32_t rgb = 0xff000000u | (padding * 0x010101u);
            if (imfill(out, area, rgb) != IM_STATUS_SUCCESS)
                throw std::runtime_error("RGA tensor padding failed");
        }

        // An odd NV12/NV21 ROI cuts through a 2x2 chroma sample. Convert in
        // full-frame coordinates first, then crop RGB without rounding the ROI.
        bool converted = yuv && odd;
        const auto rgb_dst = rga_rgb_target(out, image.full_range_yuv());
        if (!converted && improcess(in, rgb_dst, {}, roi, dst_rect, {}, IM_SYNC) != IM_STATUS_SUCCESS) {
            if (!yuv) throw std::runtime_error("RGA tensor crop/resize failed");
            converted = true;
        }
        if (converted) {
            ensure_dma_cache(&scratch, image.width, image.height, format);
            prepare_device_write(*scratch, BufferOwner::RGA, AccessIntent::Overwrite);
            const auto rgb = scratch->get_buffer();
            if (imcvtcolor(in, rgb, in.format, rgb.format,
                           image.full_range_yuv() ? IM_YUV_TO_RGB_BT601_FULL : IM_COLOR_SPACE_DEFAULT) != IM_STATUS_SUCCESS)
                throw std::runtime_error("RGA YUV to RGB conversion failed");
            mark_device_write(*scratch, BufferOwner::RGA);
            prepare_device_read(*scratch, BufferOwner::RGA);
            if (improcess(rgb, out, {}, roi, dst_rect, {}, IM_SYNC) != IM_STATUS_SUCCESS)
                throw std::runtime_error("RGA tensor RGB crop/resize failed");
        } else {
            scratch.reset();
        }
        mark_device_write(*tensor, BufferOwner::RGA);
        prepare_device_read(*tensor, BufferOwner::NPU);
        info = {{roi.x, roi.y, roi.width, roi.height}, box.rect(), box.scale,
                1 + int(fill) + int(converted), source.uploaded, fill, converted};
        valid = true;
    }
};

NPUPreprocessInfo NPU::preprocess_info() const {
    std::lock_guard<std::mutex> lock(m_runtime_mutex);
    return m_preprocess ? m_preprocess->info : NPUPreprocessInfo{};
}

NPU::NPU(ModelType model_type, const std::string& model_path, const std::string& label_path, float box_thresh, float nms_thresh)
    : m_app_ctx(std::make_unique<rknn_app_context_t>()),
      m_model_type(model_type),
      m_model_path(model_path),
      m_label_path(label_path),
      m_box_thresh(box_thresh),
      m_nms_thresh(nms_thresh),
      m_initialized(false) {
    memset(m_app_ctx.get(), 0, sizeof(rknn_app_context_t));
    const int ret = initialize_runtime(true);
    if (ret != 0) {
        throw std::runtime_error("Failed to initialize NPU model. ret=" + std::to_string(ret));
    }
}

NPU::~NPU() {
    std::lock_guard<std::mutex> lock(m_runtime_mutex);
    release_runtime();
}

int NPU::initialize_runtime(bool print_log) {
    const int init_ret = init_model_dispatch(m_model_type, m_model_path, m_app_ctx.get());
    int ret = init_ret;
    const unsigned outputs = m_app_ctx->io_num.n_output;
    const bool pose = m_model_type == ModelType::YOLO11_POSE;
    const bool seg = m_model_type == ModelType::YOLO11_SEG;
    if (ret == 0 && (pose || seg) && outputs >= 9) {
        try {
            m_preprocess = std::make_unique<NPUPreprocessState>();
            m_preprocess->split = std::make_unique<visiong::npu::split11::Decoder>(
                *m_app_ctx, pose, m_label_path, m_box_thresh, m_nms_thresh);
        } catch (...) {
            m_preprocess.reset();
            release_model_dispatch(m_model_type, m_app_ctx.get());
            throw;
        }
    } else if (ret == 0) {
        ret = init_postprocess_dispatch(m_model_type, m_label_path, m_box_thresh, m_nms_thresh, m_app_ctx.get(),
                                        &m_yolov5_post_ctx, &m_yolo11_post_ctx, &m_yolo11_seg_post_ctx,
                                        &m_yolo11_pose_post_ctx, &m_yolo26_post_ctx);
    }
    if (ret == 0) {
        m_initialized = true;
        if (print_log) {
            VISIONG_LOG_INFO("NPU", "Initialized. Model: " << m_model_path << " ["
                                                            << m_app_ctx->model_width << "x"
                                                            << m_app_ctx->model_height << "]");
        }
        return 0;
    }

    if (init_ret == 0) {
        release_model_dispatch(m_model_type, m_app_ctx.get());
        deinit_postprocess_dispatch(m_model_type, m_yolov5_post_ctx, m_yolo11_post_ctx, m_yolo11_seg_post_ctx,
                                    m_yolo11_pose_post_ctx, m_yolo26_post_ctx);
    }
    m_initialized = false;
    return ret;
}

void NPU::release_runtime() {
    m_preprocess.reset();
    m_cached_infer_cvt_dma.reset();
    if (!m_initialized) {
        deinit_postprocess_dispatch(m_model_type, m_yolov5_post_ctx, m_yolo11_post_ctx, m_yolo11_seg_post_ctx,
                                m_yolo11_pose_post_ctx, m_yolo26_post_ctx);
        return;
    }
    release_model_dispatch(m_model_type, m_app_ctx.get());
    deinit_postprocess_dispatch(m_model_type, m_yolov5_post_ctx, m_yolo11_post_ctx, m_yolo11_seg_post_ctx,
                                m_yolo11_pose_post_ctx, m_yolo26_post_ctx);
    m_initialized = false;
}

bool NPU::try_recover_runtime(const char* reason) {
    if (reason != nullptr && reason[0] != '\0') {
        VISIONG_LOG_WARN("NPU", "Runtime failure (" << reason << "), trying one-time runtime reinit...");
    } else {
        VISIONG_LOG_WARN("NPU", "Runtime failure, trying one-time runtime reinit...");
    }

    release_runtime();
    std::memset(m_app_ctx.get(), 0, sizeof(rknn_app_context_t));

    const int ret = initialize_runtime(false);
    if (ret != 0) {
        VISIONG_LOG_ERROR("NPU", "Runtime reinit failed, ret=" << ret);
        return false;
    }
    VISIONG_LOG_INFO("NPU", "Runtime reinit succeeded.");
    return true;
}

std::vector<Detection> NPU::inference(const ImageBuffer& image,
                                      const std::tuple<int, int, int, int>& roi,
                                      const std::string& format) {
    return inference_impl(image, roi, format, nullptr);
}

std::vector<Detection> NPU::inference_impl(const ImageBuffer& img_buf,
                                           const std::tuple<int, int, int, int>& roi,
                                           const std::string& model_format_str,
                                           ImageBuffer* release_after_prepare) {
    std::lock_guard<std::mutex> lock(m_runtime_mutex);
    if (!m_initialized || !img_buf.is_valid()) throw std::runtime_error("NPU invalid state or input.");

    // 1) Validate input format and infer model input format. / 1）校验输入格式，并推断模型输入格式。
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    PIXEL_FORMAT_E target_format = parse_model_input_format(model_format_str);
    
    if (visiong::is_gray8_format(img_buf.format)) {
        throw std::invalid_argument("NPU does not support Grayscale input directly. Please provide color image or convert first.");
    }

    int roi_x, roi_y, roi_w, roi_h;
    if (!normalize_roi(roi, img_buf.width, img_buf.height, roi_x, roi_y, roi_w, roi_h)) {
        roi_w = img_buf.width;
        roi_h = img_buf.height;
    }
    const int roi_offset_x = roi_x;
    const int roi_offset_y = roi_y;
    const auto box = visiong::fit_rgb_tensor(roi_w, roi_h, m_app_ctx->model_width, m_app_ctx->model_height);
    const float scale = box.scale;
    const int pad_x = box.x;
    const int pad_y = box.y;
    if (!m_preprocess) m_preprocess = std::make_unique<NPUPreprocessState>();
    m_preprocess->bind(*m_app_ctx, target_format);
    m_preprocess->prepare(img_buf, {roi_x, roi_y, roi_w, roi_h}, box, target_format,
                          (m_model_type == ModelType::YOLO26 || m_preprocess->split) ? 114 : 128, m_cached_infer_cvt_dma);

    const int max_x = img_buf.width - 1;
    const int max_y = img_buf.height - 1;
    // Synchronous RGA has finished. An asynchronous detector no longer needs
    // to keep a camera slot leased during the much longer RKNN computation.
    if (release_after_prepare) *release_after_prepare = ImageBuffer{};

    // Run inference. / 6）执行推理。
    const auto prepared = Clock::now();
    auto& timing = m_preprocess->info;
    using Milliseconds = std::chrono::duration<float, std::milli>;
    timing.prepare_ms = Milliseconds(prepared-start).count();
    if (m_preprocess->split) {
        if (visiong::npu::rknn::run_and_sync_outputs(m_app_ctx.get(), "YOLO11") != 0) {
            if (try_recover_runtime("YOLO11 split inference failed")) return {};
            throw std::runtime_error("YOLO11 split inference failed");
        }
        const auto ready = Clock::now();
        auto results = m_preprocess->split->decode(box, roi_x, roi_y, roi_w, roi_h);
        timing.native_split = true;
        timing.run_ms = Milliseconds(ready-prepared).count();
        timing.decode_ms = Milliseconds(Clock::now()-ready).count();
        return results;
    }
    if (!m_preprocess->legacy) m_preprocess->legacy = std::make_unique<object_detect_result_list>();
    auto& od_results = *m_preprocess->legacy;
    memset(&od_results, 0, sizeof(od_results));

    try {
        run_detection_dispatch(m_model_type, m_app_ctx.get(), m_yolov5_post_ctx, m_yolo11_post_ctx, m_yolo11_seg_post_ctx,
                               m_yolo11_pose_post_ctx, m_yolo26_post_ctx, scale, pad_x, pad_y, &od_results);
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        if (msg.find("inference failed") != std::string::npos && try_recover_runtime(msg.c_str())) {
            // Current frame used old tensor buffers; after reinit they are invalid. / 当前帧使用的是旧 tensor 缓冲区；重新初始化后它们已失效。
            // Drop this frame and let next frame run on fresh runtime context.
            return {};
        }
        throw;
    }

    // Pack model outputs into API-level detection objects. / 7）把模型输出封装成 API 层检测对象。
    const auto dispatched = Clock::now();
    timing.run_ms = Milliseconds(dispatched-prepared).count();
    std::vector<Detection> detections;
    detections.reserve(od_results.count);
    const bool has_native_xyxy = (m_model_type == ModelType::YOLO26 || m_model_type == ModelType::YOLO11 || m_model_type == ModelType::YOLO11_SEG);
    const bool has_pose_keypoints = (m_model_type == ModelType::YOLO11_POSE);
    const float inv_scale = (scale > 1e-6f) ? (1.0f / scale) : 1.0f;

    for (int i = 0; i < od_results.count; ++i) {
        object_detect_result* det = &od_results.results[i];
        int x1, y1, x2, y2;

        if (has_native_xyxy) {
            x1 = det->box.left + roi_offset_x;
            y1 = det->box.top + roi_offset_y;
            x2 = det->box.right + roi_offset_x;
            y2 = det->box.bottom + roi_offset_y;
        } else {
            x1 = static_cast<int>((det->box.left - pad_x) * inv_scale) + roi_offset_x;
            y1 = static_cast<int>((det->box.top - pad_y) * inv_scale) + roi_offset_y;
            x2 = static_cast<int>((det->box.right - pad_x) * inv_scale) + roi_offset_x;
            y2 = static_cast<int>((det->box.bottom - pad_y) * inv_scale) + roi_offset_y;
        }

        x1 = clamp_to_image_edge(x1, max_x);
        y1 = clamp_to_image_edge(y1, max_y);
        x2 = clamp_to_image_edge(x2, max_x);
        y2 = clamp_to_image_edge(y2, max_y);

        if (x2 > x1 && y2 > y1) {
            Detection d;
            d.box = std::make_tuple(x1, y1, x2 - x1, y2 - y1);
            d.score = std::max(0.f, std::min(1.f, det->prop));
            d.class_id = det->cls_id;
            d.label = detection_label(m_model_type, det->cls_id, m_yolov5_post_ctx, m_yolo11_post_ctx,
                                      m_yolo11_seg_post_ctx, m_yolo11_pose_post_ctx, m_yolo26_post_ctx);

            if (m_model_type == ModelType::RETINAFACE) {
                d.landmarks.reserve(5);
                for (int j = 0; j < 5; ++j) {
                    float lx = (det->point[j].x - pad_x) * inv_scale + roi_offset_x;
                    float ly = (det->point[j].y - pad_y) * inv_scale + roi_offset_y;
                    lx = std::max(0.f, std::min(lx, static_cast<float>(max_x)));
                    ly = std::max(0.f, std::min(ly, static_cast<float>(max_y)));
                    d.landmarks.emplace_back(lx, ly);
                }
            }
            if (m_model_type == ModelType::YOLO11_SEG && det->mask_point_count > 0) {
                const int limit = std::max(0, std::min(det->mask_point_count, SEG_MASK_POINT_MAX_SIZE));
                d.mask_points.reserve(limit);
                for (int j = 0; j < limit; ++j) {
                    float mx = det->mask_points[j][0] + roi_offset_x;
                    float my = det->mask_points[j][1] + roi_offset_y;
                    mx = std::max(0.f, std::min(mx, static_cast<float>(max_x)));
                    my = std::max(0.f, std::min(my, static_cast<float>(max_y)));
                    d.mask_points.emplace_back(mx, my);
                }
            }

            if (has_pose_keypoints && det->keypoint_count > 0) {
                const int limit = std::max(0, std::min(det->keypoint_count, POSE_KEYPOINT_MAX_SIZE));
                d.keypoints.reserve(limit);
                for (int j = 0; j < limit; ++j) {
                    float kx = (det->keypoints[j][0] - pad_x) * inv_scale + roi_offset_x;
                    float ky = (det->keypoints[j][1] - pad_y) * inv_scale + roi_offset_y;
                    float ks = det->keypoints[j][2];
                    kx = std::max(0.f, std::min(kx, static_cast<float>(max_x)));
                    ky = std::max(0.f, std::min(ky, static_cast<float>(max_y)));
                    ks = std::max(0.f, std::min(ks, 1.f));
                    d.keypoints.emplace_back(kx, ky, ks);
                }
            }

            detections.push_back(std::move(d));
        }
    }
    timing.decode_ms = Milliseconds(Clock::now()-dispatched).count();
    return detections;
}

std::vector<LineSegment> NPU::infer_lines(const ImageBuffer& img_buf,
                                          float score_threshold,
                                          float distance_threshold,
                                          const std::string& model_format_str) {
    std::lock_guard<std::mutex> lock(m_runtime_mutex);
    if (!m_initialized || m_model_type != ModelType::MLSD) {
        throw std::runtime_error("infer_lines can only be called on an initialized MLSD model.");
    }
    if (!img_buf.is_valid()) {
        throw std::invalid_argument("Invalid input image.");
    }
    if (visiong::is_gray8_format(img_buf.format)) {
        throw std::invalid_argument("MLSD does not support Grayscale input directly. Please provide color image or convert first.");
    }

    const PIXEL_FORMAT_E target_format = parse_model_input_format(model_format_str);
    if (!try_prepare_mlsd_input_fast(img_buf, target_format, m_app_ctx.get(), &m_cached_infer_cvt_dma)) {
        ImageBuffer converted_buffer;
        ImageBuffer resized_buffer;
        const ImageBuffer* processing_buf = &img_buf;
        if (processing_buf->format != target_format) {
            converted_buffer = processing_buf->to_format(target_format);
            processing_buf = &converted_buffer;
        }
        if (processing_buf->width != m_app_ctx->model_width || processing_buf->height != m_app_ctx->model_height) {
            resized_buffer = processing_buf->resize(m_app_ctx->model_width, m_app_ctx->model_height);
            processing_buf = &resized_buffer;
        }
        pack_rgb_to_mlsd_rgba_input(*processing_buf, m_app_ctx.get());
    }

    std::vector<LineSegment> lines;
    try {
        if (inference_mlsd_model(m_app_ctx.get(),
                                 img_buf.width,
                                 img_buf.height,
                                 score_threshold,
                                 distance_threshold,
                                 &lines) != 0) {
            throw std::runtime_error("MLSD inference failed.");
        }
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        if (msg.find("inference failed") != std::string::npos && try_recover_runtime(msg.c_str())) {
            return {};
        }
        throw;
    }
    return lines;
}

// --- FaceNet zero-copy optimized path --- / --- FaceNet 零拷贝优化路径 ---
std::vector<float> NPU::get_face_feature(const ImageBuffer& face_image) {
    std::lock_guard<std::mutex> lock(m_runtime_mutex);
    if (!m_initialized || m_model_type != ModelType::FACENET) throw std::runtime_error("Invalid model for feature extraction.");
    if (!face_image.is_valid()) throw std::invalid_argument("Invalid input image.");

    const int model_w = m_app_ctx->model_width;
    const int model_h = m_app_ctx->model_height;

    // 1) Prepare source DMA (zero-copy when possible). / 1) 准备 源 DMA (零拷贝 当 possible).
    const visiong::RgaSource src_dma_ctx(face_image);
    const RgaDmaBuffer* current_dma_buf = src_dma_ctx.current.get();

    // Fetch NPU input stride. / 获取 NPU 输入 stride。
    const auto [npu_w_stride, npu_h_stride] = resolve_npu_input_strides(*m_app_ctx, model_w, model_h);

    // 2) Prepare NPU input wrapper. / 2）准备 NPU 输入包装。
    RgaDmaBuffer npu_input_wrapper(
        m_app_ctx->input_mems[0]->fd, 
        m_app_ctx->input_mems[0]->virt_addr, 
        m_app_ctx->input_mems[0]->size,
        model_w, model_h, 
        RK_FMT_RGB888,
        npu_w_stride, npu_h_stride
    );

    // 3) RGA letterbox. Skip destination readback because NPU consumes it directly. / 3）RGA letterbox。因为 NPU 会直接消费结果，所以跳过目标读回。
    rga_letterbox_op(*current_dma_buf,
                     npu_input_wrapper,
                     {128, 128, 128},
                     src_dma_ctx.uploaded,
                     false, face_image.full_range_yuv());
    visiong::bufstate::prepare_device_read(npu_input_wrapper, visiong::bufstate::BufferOwner::NPU);

    // 4) Run inference. / 4）执行推理。
    if (visiong::npu::rknn::run_and_sync_outputs(m_app_ctx.get(), "FaceNet") != 0) {
        throw std::runtime_error("FaceNet inference execution failed.");
    }
    
    std::vector<float> feature_vector;
    output_normalization(m_app_ctx.get(), (uint8_t*)m_app_ctx->output_mems[0]->virt_addr, feature_vector);
    return feature_vector;
}

std::string NPU::recognize_plate(const ImageBuffer& plate_image) {
    std::lock_guard<std::mutex> lock(m_runtime_mutex);
    // 1. Basic state checks. / 1）基础状态检查。
    if (!m_initialized || m_model_type != ModelType::LPRNET) {
        throw std::runtime_error("recognize_plate can only be called on an initialized LPRNET model.");
    }
    if (!plate_image.is_valid()) {
        throw std::invalid_argument("Input plate_image is not valid for recognition.");
    }

    // 2) Ensure BGR888 input as required by LPRNet. / 2）确保输入符合 LPRNet 所需的 BGR888。
    // Avoid extra copies: only convert when input isn't already BGR888.
    ImageBuffer temp_bgr_buffer;
    const ImageBuffer* processing_buf = &plate_image;

    if (plate_image.format != RK_FMT_BGR888) {
        try {
            // to_format internally selects CPU (NEON) or RGA path. / to_format 内部会自动选择 CPU（NEON）或 RGA 路径。
            temp_bgr_buffer = plate_image.to_format(RK_FMT_BGR888);
            processing_buf = &temp_bgr_buffer;
        } catch (const std::exception& e) {
            throw std::runtime_error("LPRNet pre-processing failed during color conversion to BGR: " + std::string(e.what()));
        }
    }

    // 3) Resize to LPRNet input shape (94x24). / 3）缩放到 LPRNet 输入尺寸（94x24）。
    // resize() auto-selects CPU for small sizes to avoid RGA restrictions.
    ImageBuffer resized_buffer;
    if (processing_buf->width != 94 || processing_buf->height != 24) {
        try {
            resized_buffer = processing_buf->resize(94, 24);
            processing_buf = &resized_buffer;
        } catch (const std::exception& e) {
             throw std::runtime_error("LPRNet pre-processing failed during resize: " + std::string(e.what()));
        }
    }

    // 4) Copy resized input into NPU buffer with stride handling. / 4）在处理 stride 的同时，把缩放后的输入拷贝到 NPU 缓冲区。
    int bpp = get_bpp_for_format(processing_buf->format);
    
    // Use model stride from input attrs so aligned memory layout is respected. / 使用输入属性中的模型 stride，保证对齐内存布局被正确遵守。
    const int npu_w_stride =
        resolve_npu_input_strides(*m_app_ctx, m_app_ctx->model_width, m_app_ctx->model_height).first;

    visiong::bufstate::prepare_cpu_read(*processing_buf);
    copy_data_with_stride(
        m_app_ctx->input_mems[0]->virt_addr,
        npu_w_stride * bpp / 8,
        processing_buf->get_data(),
        processing_buf->w_stride * bpp / 8,
        processing_buf->height,
        processing_buf->width * bpp / 8
    );

    // 5) Flush input cache before inference. / 5）在推理前刷新输入缓存。
    const auto npu_input_view = visiong::bufstate::make_dma_view(
        m_app_ctx->input_mems[0]->fd,
        m_app_ctx->input_mems[0]->virt_addr,
        m_app_ctx->input_mems[0]->size);
    visiong::bufstate::mark_cpu_write(npu_input_view);
    visiong::bufstate::prepare_device_read(npu_input_view, visiong::bufstate::BufferOwner::NPU);

    // 6) Inference and decoding. / 6）执行推理与解码。
    lprnet_result result;
    if (inference_lprnet_model(m_app_ctx.get(), &result) != 0) {
        throw std::runtime_error("LPRNet model inference failed.");
    }

    return result.plate_name;
}

float NPU::get_feature_distance(const std::vector<float>& f1, const std::vector<float>& f2) {
    if (f1.size() != 128 || f2.size() != 128) return 100.0f;
    float sum = 0;
    for(int i=0; i<128; ++i) { float d = f1[i] - f2[i]; sum += d*d; }
    return std::sqrt(sum);
}

bool NPU::is_initialized() const {
    std::lock_guard<std::mutex> lock(m_runtime_mutex);
    return m_initialized;
}

int NPU::get_model_width() const {
    std::lock_guard<std::mutex> lock(m_runtime_mutex);
    return m_initialized ? m_app_ctx->model_width : 0;
}

int NPU::get_model_height() const {
    std::lock_guard<std::mutex> lock(m_runtime_mutex);
    return m_initialized ? m_app_ctx->model_height : 0;
}

