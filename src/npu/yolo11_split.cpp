// SPDX-License-Identifier: LGPL-3.0-or-later
#include "internal/yolo11_split.h"

#include "internal/npu_common.h"
#include "internal/segment_mask.h"
#include "internal/yolo_common.h"
#include <opencv2/imgproc.hpp>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace visiong::npu::split11 {
namespace {
Tensor native(const rknn_app_context_t& app, unsigned i, const std::string& name,
              uint32_t c, uint32_t w, uint32_t h) {
    const auto& a = app.output_attrs[i];
    const auto* mem = app.output_mems[i];
    const unsigned blocks = (c+15)/16;
    // Native dimensions alone cannot distinguish e.g. 51 channels from 64.
    rknn_tensor_attr logical{};
    logical.index = i;
    if (rknn_query(app.rknn_ctx, RKNN_QUERY_OUTPUT_ATTR, &logical, sizeof logical) != RKNN_SUCC ||
        logical.n_dims != 4 || logical.dims[0] != 1 ||
        !((logical.fmt == RKNN_TENSOR_NCHW && logical.dims[1] == c &&
           logical.dims[2] == h && logical.dims[3] == w) ||
          (logical.fmt == RKNN_TENSOR_NHWC && logical.dims[1] == h &&
           logical.dims[2] == w && logical.dims[3] == c)) ||
        std::string_view(a.name, strnlen(a.name, sizeof a.name)) != name ||
        !mem || !mem->virt_addr || mem->size < a.size_with_stride ||
        a.fmt != RKNN_TENSOR_NC1HWC2 || a.type != RKNN_TENSOR_INT8 ||
        a.qnt_type != RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC || a.n_dims != 5 ||
        a.dims[0] != 1 || a.dims[1] != blocks || a.dims[2] != h ||
        a.dims[3] != w || a.dims[4] != 16) {
        throw std::invalid_argument("YOLO11 split output " + std::to_string(i) +
            " must be " + name + " (" + std::to_string(c) +
            " channels, NC1HWC2 int8). Use export_yolo11_rv1106.py.");
    }
    return Tensor::bind(mem->virt_addr, a.size_with_stride, w,h,blocks,a.w_stride,a.h_stride,a.zp,a.scale);
}

std::vector<std::string> coco80() {
    return {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
        "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
        "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
        "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
        "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
        "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    };
}
} // namespace

Decoder::Decoder(rknn_app_context_t& app, bool is_pose, const std::string& label_file,
                 float threshold, float iou)
    : pose(is_pose), nms(iou) {
    const int w = app.model_width, h = app.model_height;
    if (app.io_num.n_input != 1 || app.io_num.n_output != (pose ? 9u : 10u) ||
        app.model_channel != 3 || w < 32 || h < 32 || w%32 || h%32 ||
        w > 2048 || h > 2048 || !(iou >= 0 && iou <= 1))
        throw std::invalid_argument("Invalid YOLO11 split head model or NMS settings");
    const unsigned nc = pose ? 1u : 80u;
    if (label_file.empty())
        labels = pose ? std::vector<std::string>{"person"} : coco80();
    else if (yolo::load_non_empty_lines(label_file.c_str(), &labels, nullptr) != 0 || labels.size() != nc)
        throw std::invalid_argument("YOLO11 expects " + std::to_string(nc) + " labels in " + label_file);

    for (int i = 0; i < 3; ++i) {
        const int stride = 8 << i;
        const std::string suffix = "_s" + std::to_string(stride);
        const auto reg = native(app, 3*i, "vg_dfl"+suffix, 64,w/stride,h/stride);
        const auto cls = native(app, 3*i+1, "vg_score"+suffix, nc,w/stride,h/stride);
        const auto aux = native(app, 3*i+2, (pose ? "vg_joints" : "vg_coeff")+suffix,
                                pose ? 51 : 32,w/stride,h/stride);
        selector.levels[i].setup(reg,cls,aux,stride,nc,threshold);
    }
    if (pose) return;
    prototype = native(app,9,"vg_proto_s4",32,w/4,h/4);
    if (const char* env = std::getenv("VISIONG_YOLO11_SEG_MASK_TOPK"); env && *env) {
        char* end = nullptr;
        const long v = std::strtol(env,&end,10);
        if (end != env && !*end) topk = int(std::clamp(v,0L,128L));
    }
}

std::vector<Detection> Decoder::decode(const Letterbox& fit, int x, int y, int w, int h) {
    if (w <= 0 || h <= 0 || w > 65535 || h > 65535 || fit.w <= 0 || fit.h <= 0)
        throw std::invalid_argument("Unsupported YOLO11 ROI size");
    const float sx = float(w)/fit.w, sy = float(h)/fit.h;
    const auto& selected = selector.select(nms,{float(fit.x), float(fit.y),
                                               float(fit.x+fit.w),float(fit.y+fit.h)});
    std::vector<Detection> out;
    out.reserve(selected.size());
    // Bound memory even for pathological, highly fragmented masks.
    size_t budget = 512 * 1024;
    for (const auto& s : selected) {
        const int l = std::clamp(int(std::floor((s.box.x0-fit.x)*sx)),0,w);
        const int t = std::clamp(int(std::floor((s.box.y0-fit.y)*sy)),0,h);
        const int r = std::clamp(int(std::ceil((s.box.x1-fit.x)*sx)),0,w);
        const int b = std::clamp(int(std::ceil((s.box.y1-fit.y)*sy)),0,h);
        if (r <= l || b <= t) continue;
        Detection& d = out.emplace_back();
        d.box = {x+l,y+t,r-l,b-t};
        d.class_id = s.cell.cls;
        d.label = labels[d.class_id];
        d.score = s.cell.score;
        if (pose) {
            d.keypoints.reserve(17);
            const auto& level = selector.levels[s.cell.level];
            for (int i = 0; i < 17; ++i) {
                const auto [px,py,p] = level.joint(s.cell,i);
                d.keypoints.emplace_back(x+std::clamp((px-fit.x)*sx,0.f,float(w-1)),
                                         y+std::clamp((py-fit.y)*sy,0.f,float(h-1)),p);
            }
        } else if (budget && int(out.size()) <= topk) {
            const float dx = .25f/sx, dy = .25f/sy;
            segment(d,s.cell,(l+.5f)*dx+fit.x*.25f-.5f,
                    (t+.5f)*dy+fit.y*.25f-.5f,dx,dy,budget);
        }
    }
    return out;
}

void Decoder::segment(Detection& d, const Candidate& cell, float x, float y,
                      float dx, float dy, size_t& budget) {
    const auto [left,top,w,h] = d.box;
    const int px = std::clamp(int(std::floor(x)),0,prototype.w-1);
    const int py = std::clamp(int(std::floor(y)),0,prototype.h-1);
    const int cols = 1+std::clamp(int(std::ceil(x+(w-1)*dx)),px,prototype.w-1)-px;
    const int rows = 1+std::clamp(int(std::ceil(y+(h-1)*dy)),py,prototype.h-1)-py;
    logits.resize(rows*cols);
    const auto& level = selector.levels[cell.level];
    const MaskWeights weights(level.extra,cell.x,cell.y,prototype.zp);
    for (int j = 0; j < rows; ++j)
        weights.row(prototype.at(px,py+j,0),prototype.at(px,py+j,1),logits.data()+j*cols,cols);

    auto mask = std::make_shared<SegmentMask>(w,h);
    mask->runs.reserve(std::min(budget,size_t(h)));
    bool overflow = false;
    rasterize(logits.data(),cols,rows,x-px,y-py,dx,dy,w,h,[&](int j,int a,int b) {
        if (mask->runs.size() >= budget) overflow = true;
        else mask->append(j,a,b);
    });
    if (overflow) { budget = 0; return; }
    budget -= mask->runs.size();
    d.mask = mask;
    if (!mask->area) return;

    // Preserve the older contour API at prototype resolution. Rendering and
    // .mask use all components and holes, never this simplified polygon.
    bitmap.resize(logits.size());
    for (size_t i=0; i<bitmap.size(); ++i) bitmap[i] = logits[i]>0 ? 255 : 0;
    cv::Mat small(rows,cols,CV_8UC1,bitmap.data());
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(small,contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty()) return;
    size_t best = 0;
    double area = -1;
    for (size_t i = 0; i < contours.size(); ++i) {
        const double a = cv::contourArea(contours[i]);
        if (a > area) { area = a; best = i; }
    }
    std::vector<cv::Point> poly;
    cv::approxPolyDP(contours[best],poly,.75,true);
    const size_t n = std::min<size_t>(poly.size(),128);
    d.mask_points.reserve(n);
    for (size_t i=0; i<n; ++i) {
        const auto p = poly[i * poly.size()/n];
        d.mask_points.emplace_back(left+std::clamp((px+p.x-x)/dx,0.f,float(w-1)),
                                   top+std::clamp((py+p.y-y)/dy,0.f,float(h-1)));
    }
}

} // namespace visiong::npu::split11
