// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "visiong/npu/NPU.h"
#include "letterbox.h"
#include "yolo11_decode.h"

namespace visiong::npu::split11 {

class Decoder {
    bool pose;
    float nms;
    int topk = 128;
    Selector selector;
    Tensor prototype;
    std::vector<std::string> labels;
    std::vector<float> logits;
    std::vector<unsigned char> bitmap;

    void segment(Detection& d, const Candidate& cell, float x, float y, float dx, float dy, size_t& budget);

public:
    Decoder(rknn_app_context_t& app, bool is_pose, const std::string& label_file,
            float threshold, float iou);
    std::vector<Detection> decode(const Letterbox& fit, int x, int y, int w, int h);
};

} // namespace visiong::npu::split11
