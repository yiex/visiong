// SPDX-License-Identifier: LGPL-3.0-or-later
#include "visiong/npu/NPUPipeline.h"
#include "core/internal/queued_frame.h"
#include <chrono>
#include <condition_variable>
#include <exception>
#include <stdexcept>
#include <thread>
#include <utility>

struct NPUPipeline::Impl {
    using Clock = std::chrono::steady_clock;
    struct Input {
        Clock::time_point start;
        int64_t id;
        ImageBuffer image;
        std::tuple<int,int,int,int> roi;
        std::string format;
    };

    NPU& model;
    std::mutex producer;
    std::mutex mutex;
    std::condition_variable changed;
    std::optional<Input> next;
    std::optional<NPUResult> output;
    std::exception_ptr error;
    std::thread worker;
    NPUPipelineStats counts;

    explicit Impl(NPU& net) : model(net) {}

    void check_error() {
        if (error) std::rethrow_exception(std::exchange(error, {}));
    }

    void run() {
        using std::chrono::microseconds;
        using std::chrono::duration_cast;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            changed.wait(lock, [&] { return next || counts.closed; });
            if (!next) return;
            Input job = std::move(*next);
            next.reset();
            counts.pending = false;
            counts.busy = true;
            lock.unlock();
            NPUResult result;
            std::exception_ptr failure;
            try {
                const auto start = Clock::now();
                result.frame_id = job.id;
                result.detections = model.inference_impl(job.image, job.roi, job.format, &job.image);
                const auto end = Clock::now();
                result.inference_us = duration_cast<microseconds>(end - start).count();
                result.latency_us = duration_cast<microseconds>(end - job.start).count();
            } catch (...) {
                failure = std::current_exception();
            }
            job.image = ImageBuffer{};
            lock.lock();
            counts.busy = false;
            if (failure) {
                ++counts.errors;
                error = failure;
                if (next) {
                    next.reset();
                    ++counts.superseded;
                    counts.pending = false;
                }
            } else {
                ++counts.completed;
                if (output) ++counts.uncollected;
                output = std::move(result);
            }
            changed.notify_all();
        }
    }
};

NPUPipeline::NPUPipeline(NPU& model) : impl_(std::make_unique<Impl>(model)) {}
NPUPipeline::~NPUPipeline() { close(); }

bool NPUPipeline::submit(const ImageBuffer& image, int64_t frame_id,
                         const std::tuple<int,int,int,int>& roi,
                         const std::string& model_format, bool copy) {
    if (!image.is_valid() || frame_id < -1) throw std::invalid_argument("Invalid NPU pipeline input");
    auto& s = *impl_;
    std::lock_guard<std::mutex> producer(s.producer);
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.counts.closed) return false;
        s.check_error();
    }
    const auto now = Impl::Clock::now();
    visiong::QueuedFrame frame(image, copy);
    Impl::Input input{now, frame_id, std::move(frame.image), roi, model_format};
    std::optional<Impl::Input> replaced;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.check_error();
        if (!s.worker.joinable()) s.worker = std::thread(&Impl::run, &s);
        if (s.next) {
            replaced = std::move(s.next);
            ++s.counts.superseded;
        }
        if (input.id < 0) input.id = static_cast<int64_t>(s.counts.submitted);
        s.next = std::move(input);
        ++s.counts.submitted;
        if (frame.copied) ++s.counts.queue_copies;
        s.counts.pending = true;
    }
    s.changed.notify_all();
    return true;
}

std::optional<NPUResult> NPUPipeline::poll(int timeout_ms) {
    if (timeout_ms < 0) throw std::invalid_argument("NPU poll timeout must be non-negative");
    auto& s = *impl_;
    std::unique_lock<std::mutex> lock(s.mutex);
    if (timeout_ms > 0) {
        s.changed.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                           [&] { return s.output || s.error || (!s.counts.busy && !s.next); });
    }
    s.check_error();
    return std::exchange(s.output, std::nullopt);
}

NPUPipelineStats NPUPipeline::stats() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->counts;
}

void NPUPipeline::close() {
    auto& s = *impl_;
    std::lock_guard<std::mutex> producer(s.producer);
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.counts.closed = true;
    }
    s.changed.notify_all();
    if (s.worker.joinable()) s.worker.join();
}
