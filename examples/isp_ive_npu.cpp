// SPDX-License-Identifier: LGPL-3.0-or-later
// RV1106. Run with a YOLO11 detection .rknn and its labels as arguments.
// Every camera frame goes through RVE. RKNN takes the latest available frame.
#include <visiong/core/Camera.h>
#include <visiong/modules/IVE.h>
#include <visiong/npu/NPUPipeline.h>

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <unistd.h>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s yolo11n.rknn labels.txt\n", argv[0]);
        return 2;
    }
    ::alarm(45);
    try {
        NPU model(ModelType::YOLO11, argv[1], argv[2]);
        NPUPipeline net(model);
        IVE& ive = IVE::get_instance();
        Camera camera(640, 480, "yuv");
        camera.skip(20);
        constexpr int frames = 300;
        int64_t last = -1;
        auto receive = [&] {
            if (auto result = net.poll()) {
                if (result->frame_id <= last) throw std::runtime_error("Out-of-order result");
                last = result->frame_id;
                // result->detections are in the coordinates of frame 'last'.
            }
        };
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < frames; ++i) {
            ImageBuffer image = camera.snapshot_latest();
            receive();
            if (!net.submit(image, i)) throw std::runtime_error("Pipeline closed");
            auto mask = ive.threshold(image.luma(), 96);
            auto counts = ive.hist(mask);
            if (counts.size() != 256 || counts[0] + counts[255] != unsigned(image.width * image.height))
                throw std::runtime_error("Unexpected mask");
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const auto cap = camera.capture_info();
        camera.release();  // The last submitted frame is still valid.
        net.close();
        receive();
        const auto stats = net.stats();
        const auto transfers = ive.stats();
        if (last != frames - 1 || !stats.completed || stats.errors ||
            stats.completed + stats.superseded != frames || cap.damaged || cap.requeue_errors)
            throw std::runtime_error("Pipeline did not drain cleanly");
        std::printf("RESULT C++ %.2f fps, %llu inferences, %llu replaced, %llu RVE DMA inputs, "
                    "%llu camera copies, %llu queue copies, last %lld\n",
                    frames / seconds, (unsigned long long)stats.completed,
                    (unsigned long long)stats.superseded, (unsigned long long)transfers.gray_inputs_dma,
                    (unsigned long long)cap.cpu_copies, (unsigned long long)stats.queue_copies,
                    (long long)last);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Failed: %s\n", e.what());
        return 1;
    }
}
