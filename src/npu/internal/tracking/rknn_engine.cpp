// SPDX-License-Identifier: LGPL-3.0-or-later
#include "rknn_engine.h"
#include "common/internal/dma_alloc.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string.h>

#include "engine_helper.h"
#include "logging.h"

namespace {

using SteadyClock = std::chrono::steady_clock;

static inline double elapsed_ms(const SteadyClock::time_point& start, const SteadyClock::time_point& end)
{
    return std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(end - start).count();
}

static bool rknn_profile_enabled()
{
    static const bool enabled = []() {
        const char* env = std::getenv("VISIONG_PROFILE_RKNN");
        return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

struct RKRunTiming
{
    double query_in_ms = 0.0;
    double prep_in_ms = 0.0;
    double set_in_ms = 0.0;
    double query_out_ms = 0.0;
    double prep_out_ms = 0.0;
    double set_out_ms = 0.0;
    double run_ms = 0.0;
    double copy_out_ms = 0.0;
    double cleanup_ms = 0.0;
    double total_ms = 0.0;
};

struct RKProfileBucket
{
    uint64_t calls = 0;
    double query_in_ms = 0.0;
    double prep_in_ms = 0.0;
    double set_in_ms = 0.0;
    double query_out_ms = 0.0;
    double prep_out_ms = 0.0;
    double set_out_ms = 0.0;
    double run_ms = 0.0;
    double copy_out_ms = 0.0;
    double cleanup_ms = 0.0;
    double total_ms = 0.0;
};

static const char* classify_rknn_run(const std::vector<tensor_data_s>& inputs, const std::vector<tensor_data_s>& outputs)
{
    if (inputs.size() == 2 && outputs.size() == 2)
    {
        return "H";
    }

    if (inputs.size() == 1 && outputs.size() == 1)
    {
        return (inputs[0].attr.size > 100000) ? "X" : "T";
    }

    return "UNK";
}

static void record_rknn_profile(const char* tag, const RKRunTiming& t)
{
    static std::mutex profile_mu;
    static RKProfileBucket bucket_t;
    static RKProfileBucket bucket_x;
    static RKProfileBucket bucket_h;
    static RKProfileBucket bucket_unk;

    RKProfileBucket* bucket = &bucket_unk;
    if (std::strcmp(tag, "T") == 0)
    {
        bucket = &bucket_t;
    }
    else if (std::strcmp(tag, "X") == 0)
    {
        bucket = &bucket_x;
    }
    else if (std::strcmp(tag, "H") == 0)
    {
        bucket = &bucket_h;
    }

    std::lock_guard<std::mutex> lock(profile_mu);
    bucket->calls += 1;
    bucket->query_in_ms += t.query_in_ms;
    bucket->prep_in_ms += t.prep_in_ms;
    bucket->set_in_ms += t.set_in_ms;
    bucket->query_out_ms += t.query_out_ms;
    bucket->prep_out_ms += t.prep_out_ms;
    bucket->set_out_ms += t.set_out_ms;
    bucket->run_ms += t.run_ms;
    bucket->copy_out_ms += t.copy_out_ms;
    bucket->cleanup_ms += t.cleanup_ms;
    bucket->total_ms += t.total_ms;

    if ((bucket->calls % 240) == 0)
    {
        const double inv = 1.0 / static_cast<double>(bucket->calls);
        NN_LOG_INFO("[RKNNProfile][%s] calls=%llu avg_ms: total=%.4f query_in=%.4f prep_in=%.4f set_in=%.4f query_out=%.4f prep_out=%.4f set_out=%.4f run=%.4f copy_out=%.4f cleanup=%.4f",
                    tag,
                    static_cast<unsigned long long>(bucket->calls),
                    bucket->total_ms * inv,
                    bucket->query_in_ms * inv,
                    bucket->prep_in_ms * inv,
                    bucket->set_in_ms * inv,
                    bucket->query_out_ms * inv,
                    bucket->prep_out_ms * inv,
                    bucket->set_out_ms * inv,
                    bucket->run_ms * inv,
                    bucket->copy_out_ms * inv,
                    bucket->cleanup_ms * inv);
    }
}

} // namespace

nn_error_e RKEngine::LoadModelFile(const char *model_file, bool clear_scratch)
{
    int model_len = 0;
    auto model = load_model(model_file, &model_len);
    if (model == nullptr)
    {
        NN_LOG_ERROR("load model file %s fail!", model_file);
        return NN_LOAD_MODEL_FAIL;
    }

    // The release runtime supports the internal-only flag. Some older SDK
    // headers shipped with the cross-toolchain do not declare its name.
#ifdef RKNN_FLAG_INTERNAL_ALLOC_OUTSIDE
    constexpr uint32_t external_scratch = RKNN_FLAG_INTERNAL_ALLOC_OUTSIDE;
#else
    constexpr uint32_t external_scratch = 0x00000200u;
#endif
    int ret = rknn_init(&rknn_ctx_, model, model_len, clear_scratch ? external_scratch : 0, nullptr);
    free(model);
    model = nullptr;
    if (ret < 0)
    {
        NN_LOG_ERROR("rknn_init fail! ret=%d", ret);
        return NN_RKNN_INIT_FAIL;
    }

    NN_LOG_INFO("rknn_init success!");
    ctx_created_ = true;

    rknn_sdk_version version;
    ret = rknn_query(rknn_ctx_, RKNN_QUERY_SDK_VERSION, &version, sizeof(rknn_sdk_version));
    if (ret < 0)
    {
        NN_LOG_ERROR("rknn_query fail! ret=%d", ret);
        return NN_RKNN_QUERY_FAIL;
    }
    NN_LOG_INFO("RKNN API version: %s", version.api_version);
    NN_LOG_INFO("RKNN Driver version: %s", version.drv_version);

    rknn_input_output_num io_num;
    ret = rknn_query(rknn_ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC)
    {
        NN_LOG_ERROR("rknn_query fail! ret=%d", ret);
        return NN_RKNN_QUERY_FAIL;
    }
    NN_LOG_INFO("model input num: %d, output num: %d", io_num.n_input, io_num.n_output);

    if (io_num.n_input < 1 || io_num.n_input > 2 || io_num.n_output != io_num.n_input)
        return NN_IO_NUM_NOT_MATCH;
    if (clear_scratch) {
        rknn_mem_size sizes{};
        if (rknn_query(rknn_ctx_, RKNN_QUERY_MEM_SIZE, &sizes, sizeof(sizes)) != RKNN_SUCC)
            return NN_RKNN_QUERY_FAIL;
        if (sizes.total_internal_size) {
            scratch_ = rknn_create_mem(rknn_ctx_, sizes.total_internal_size);
            if (!scratch_ || !scratch_->virt_addr || scratch_->size < sizes.total_internal_size ||
                rknn_set_internal_mem(rknn_ctx_, scratch_) != RKNN_SUCC)
                return NN_RKNN_INIT_FAIL;
        }
    }
    input_num_ = io_num.n_input;
    output_num_ = io_num.n_output;

    NN_LOG_INFO("input tensors:");
    for (uint32_t i = 0; i < io_num.n_input; ++i)
    {
        rknn_tensor_attr attr{};
        attr.index = i;
        ret = rknn_query(rknn_ctx_, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr));
        if (ret != RKNN_SUCC)
        {
            NN_LOG_ERROR("rknn_query fail! ret=%d", ret);
            return NN_RKNN_QUERY_FAIL;
        }
        print_tensor_attr(&attr);
        NN_LOG_INFO("    input_stride: w_stride=%u, h_stride=%u, size_with_stride=%u, pass_through=%u",
                    attr.w_stride,
                    attr.h_stride,
                    attr.size_with_stride,
                    attr.pass_through);
        in_shapes_.push_back(rknn_tensor_attr_convert(attr));
    }

    NN_LOG_INFO("output tensors:");
    for (uint32_t i = 0; i < io_num.n_output; ++i)
    {
        rknn_tensor_attr attr{};
        attr.index = i;
        ret = rknn_query(rknn_ctx_, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr));
        if (ret != RKNN_SUCC)
        {
            NN_LOG_ERROR("rknn_query fail! ret=%d", ret);
            return NN_RKNN_QUERY_FAIL;
        }
        print_tensor_attr(&attr);
        out_shapes_.push_back(rknn_tensor_attr_convert(attr));
    }

    return NN_SUCCESS;
}

const std::vector<tensor_attr_s> &RKEngine::GetInputShapes()
{
    return in_shapes_;
}

const std::vector<tensor_attr_s> &RKEngine::GetOutputShapes()
{
    return out_shapes_;
}

void RKEngine::release_io()
{
    for (auto* mem : input_mems_)
        if (mem) rknn_destroy_mem(rknn_ctx_, mem);
    for (auto* mem : output_mems_)
        if (mem) rknn_destroy_mem(rknn_ctx_, mem);
    input_mems_.clear();
    output_mems_.clear();
}

nn_error_e RKEngine::Run(std::vector<tensor_data_s>& inputs,
                         std::vector<tensor_data_s>& outputs, bool want_float)
{
    (void)want_float;
    if (!ctx_created_) return NN_RKNN_MODEL_NOT_LOAD;
    if (inputs.size() != input_num_ || outputs.size() != output_num_ || inputs.empty() || outputs.empty())
        return NN_IO_NUM_NOT_MATCH;

    const bool profile = rknn_profile_enabled();
    RKRunTiming timing{};
    const auto start = profile ? SteadyClock::now() : SteadyClock::time_point{};
    auto last = start;
    auto mark = [&](double& value) {
        if (!profile) return;
        const auto now = SteadyClock::now();
        value += elapsed_ms(last, now);
        last = now;
    };
    auto fail = [&](nn_error_e code) {
        release_io();
        return code;
    };

    // Each tracker has three private, fixed-shape RKNN contexts. Model loading,
    // init and track are serialized by NanoTrack. Bind once per context and
    // release on any failed bind/run, so a retry never reuses partial bindings.
    if (input_mems_.empty()) {
        output_mems_.resize(outputs.size(), nullptr);
        input_mems_.resize(inputs.size(), nullptr);
        auto bind = [&](const std::vector<tensor_data_s>& tensors,
                        std::vector<rknn_tensor_mem*>& bindings, bool input) {
            for (size_t i = 0; i < tensors.size(); ++i) {
                rknn_tensor_attr attr{};
                attr.index = static_cast<uint32_t>(i);
                const auto query = input ? RKNN_QUERY_NATIVE_INPUT_ATTR : RKNN_QUERY_OUTPUT_ATTR;
                if (rknn_query(rknn_ctx_, query, &attr, sizeof(attr)) != RKNN_SUCC)
                    return false;
                mark(input ? timing.query_in_ms : timing.query_out_ms);
                const auto& host = tensors[i].attr;
                if (input && attr.fmt == RKNN_TENSOR_NC1HWC2) {
                    attr.pass_through = 1;
                } else {
                    attr.type = rknn_type_convert(host.type);
                    attr.fmt = rknn_layout_convert(host.layout);
                    attr.pass_through = 0;
                }
                const auto bytes = attr.size_with_stride ? attr.size_with_stride : attr.size;
                if (!bytes || !host.size || host.size > bytes) return false;
                auto*& mem = bindings[i];
                mem = rknn_create_mem(rknn_ctx_, bytes);
                if (!mem || !mem->virt_addr || mem->size < bytes) return false;
                if (input && bytes > host.size)
                    std::memset(static_cast<uint8_t*>(mem->virt_addr) + host.size, 0, bytes - host.size);
                mark(input ? timing.prep_in_ms : timing.prep_out_ms);
                if (rknn_set_io_mem(rknn_ctx_, mem, &attr) != RKNN_SUCC)
                    return false;
                mark(input ? timing.set_in_ms : timing.set_out_ms);
            }
            return true;
        };
        if (!bind(inputs, input_mems_, true)) return fail(NN_RKNN_INPUT_SET_FAIL);
        if (!bind(outputs, output_mems_, false)) return fail(NN_RKNN_OUTPUT_GET_FAIL);
    }

    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& host = inputs[i];
        auto* mem = input_mems_[i];
        if (!host.data || host.attr.size > mem->size) return fail(NN_RKNN_INPUT_SET_FAIL);
        std::memcpy(mem->virt_addr, host.data, host.attr.size);
        if (mem->fd >= 0) dma_sync_cpu_to_device(mem->fd);
    }
    if (scratch_) {
        if (scratch_->fd >= 0 && dma_sync_device_to_cpu(scratch_->fd)) return fail(NN_RKNN_RUNTIME_ERROR);
        std::memset(scratch_->virt_addr, 0, scratch_->size);
        if (scratch_->fd >= 0 && dma_sync_cpu_to_device(scratch_->fd)) return fail(NN_RKNN_RUNTIME_ERROR);
    }
    mark(timing.prep_in_ms);
    if (rknn_run(rknn_ctx_, nullptr) < 0) return fail(NN_RKNN_RUNTIME_ERROR);
    mark(timing.run_ms);
    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto& host = outputs[i];
        auto* mem = output_mems_[i];
        if (!host.data || host.attr.size > mem->size) return fail(NN_RKNN_OUTPUT_GET_FAIL);
        if (mem->fd >= 0) dma_sync_device_to_cpu(mem->fd);
        std::memcpy(host.data, mem->virt_addr, host.attr.size);
    }
    mark(timing.copy_out_ms);
    if (profile) {
        timing.total_ms = elapsed_ms(start, last);
        record_rknn_profile(classify_rknn_run(inputs, outputs), timing);
    }
    return NN_SUCCESS;
}

RKEngine::~RKEngine()
{
    if (ctx_created_)
    {
        release_io();
        if (scratch_) rknn_destroy_mem(rknn_ctx_, scratch_);
        rknn_destroy(rknn_ctx_);
        NN_LOG_INFO("rknn context destroyed!");
    }
}

std::shared_ptr<NNEngine> CreateRKNNEngine()
{
    return std::make_shared<RKEngine>();
}

