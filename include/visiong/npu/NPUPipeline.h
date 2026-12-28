// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include "visiong/npu/NPU.h"
#include <cstdint>
#include <optional>

struct NPUResult {
    int64_t frame_id = -1;
    int64_t inference_us = 0;
    int64_t latency_us = 0;
    std::vector<Detection> detections;
};

struct NPUPipelineStats {
    uint64_t submitted = 0;
    uint64_t superseded = 0;
    uint64_t completed = 0;
    uint64_t uncollected = 0;
    uint64_t queue_copies = 0;
    uint64_t errors = 0;
    bool pending = false;
    bool busy = false;
    bool closed = false;
};

// One executing inference, at most one waiting frame and one unread result.
// In C++ the model must outlive the pipeline. Python retains it automatically.
class NPUPipeline {
public:
    explicit NPUPipeline(NPU& model);
    ~NPUPipeline();
    NPUPipeline(const NPUPipeline&) = delete;
    NPUPipeline& operator=(const NPUPipeline&) = delete;

    // Held DMA images must stay read-only until their result or close.
    // copy=true snapshots the pixels before returning.
    bool submit(const ImageBuffer& image, int64_t frame_id = -1,
                const std::tuple<int,int,int,int>& roi = {0,0,0,0},
                const std::string& model_format = "rgb", bool copy = false);
    std::optional<NPUResult> poll(int timeout_ms = 0);
    NPUPipelineStats stats() const;
    void close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
