// SPDX-License-Identifier: LGPL-3.0-or-later
// Derived NNEngine implementation for RKNN backend. / Derived NNEngine 实现 用于 RKNN backend.

#ifndef RK3588_DEMO_RKNN_ENGINE_H
#define RK3588_DEMO_RKNN_ENGINE_H

#include "engine.h"

#include <vector>

#include <rknn_api.h>

class RKEngine : public NNEngine
{
public:
    RKEngine() : rknn_ctx_(0), ctx_created_(false), input_num_(0), output_num_(0){}
    ~RKEngine() override;

    nn_error_e LoadModelFile(const char* model_file, bool clear_scratch = false) override;
    const std::vector<tensor_attr_s> &GetInputShapes() override;
    const std::vector<tensor_attr_s> &GetOutputShapes() override;
    nn_error_e Run(std::vector<tensor_data_s> &inputs, std::vector<tensor_data_s> &outputs, bool want_float) override;

private:
    void release_io();
    std::vector<rknn_tensor_mem*> input_mems_, output_mems_;
    rknn_tensor_mem* scratch_ = nullptr;
    rknn_context rknn_ctx_;
    bool ctx_created_;

    uint32_t input_num_;
    uint32_t output_num_;

    std::vector<tensor_attr_s> in_shapes_;
    std::vector<tensor_attr_s> out_shapes_;
};

#endif // RK3588_DEMO_RKNN_ENGINE_H

