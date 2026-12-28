// SPDX-License-Identifier: LGPL-3.0-or-later
// c++ -std=c++17 -Isrc scripts/check_gc2093_mode.cpp -o /tmp/check-gc
#include "core/internal/gc2093_mode.h"
#include <cassert>
#include <cstdio>
#include <functional>

using namespace visiong::camera;


struct FakePad {
    unsigned width = 1920;
    unsigned height = 1080;
    unsigned code = MEDIA_BUS_FMT_SRGGB10_1X10;
    unsigned rate = 90;
    bool reject_try = false;
    bool reject_active = false;
    bool ignore_set = false;
    int writes = 0;

    bool operator()(unsigned long cmd, void* arg) {
        if (cmd == VIDIOC_SUBDEV_G_FRAME_INTERVAL) {
            auto& f = *static_cast<v4l2_subdev_frame_interval*>(arg);
            assert(f.pad == 0);
            f.interval = {10000, 10000 * rate};
            return true;
        }
        auto& f = *static_cast<v4l2_subdev_format*>(arg);
        assert(f.pad == 0);
        if (cmd == VIDIOC_SUBDEV_S_FMT) {
            if (f.which == V4L2_SUBDEV_FORMAT_TRY) {
                if (reject_try) f.format.width = 1920;
                return true;
            }
            ++writes;
            if (reject_active) return false;
            if (!ignore_set) { width = f.format.width; height = f.format.height; }
            return true;
        }
        assert(cmd == VIDIOC_SUBDEV_G_FMT && f.which == V4L2_SUBDEV_FORMAT_ACTIVE);
        f.format.width = width;
        f.format.height = height;
        f.format.code = code;
        return true;
    }
};

int main(int argc, char** argv) {
    const auto& window = *gc_window("720p90");
    const auto all = [](const SensorWindow&) { return true; };
    for (const auto& dims : {std::pair<int, int>{320, 180}, {320, 240}, {640, 360}, {640, 480},
                             {640, 640}, {960, 540}, {1280, 720}, {1920, 1080}}) {
        assert(!gc_select("auto", false, dims.first, dims.second, all));
        assert(!gc_select("full", false, dims.first, dims.second, all));
    }
    assert(gc_select("window", false, 640, 360, all) == gc_window("540p120"));
    assert(gc_select("window", false, 320, 240, all) == gc_window("480p126"));
    assert(gc_select("window", false, 640, 480, all) == gc_window("540p120"));
    for (int side : {224, 320, 480, 640}) {
        assert(gc_select("window", false, side, side, all) == gc_window("640x640p105"));
        assert(!gc_select("window", true, side, side, all));
    }
    assert(gc_select("window", false, 640, 640, [](const SensorWindow& m) { return m.width != m.height; }) == &window);
    assert(gc_select("window", false, 720, 720, all) == &window);
    assert(!gc_select("window", false, 800, 800, all));
    assert(!gc_select("640x640p105", false, 800, 480, all));
    assert(!gc2093_cadence(1000, 101000, 12, 126));
    uint32_t hdr = 5;
    bool busy = true;
    int writes = 0;
    const auto sensor = [&](unsigned long request, void* cfg) {
        if (request == 0x808856c4) { std::memcpy(cfg, &hdr, 4); return true; }
        assert(request == 0x408856c5);
        if (busy) return false;
        ++writes;
        std::memcpy(&hdr, cfg, 4);
        return true;
    };
    assert(!gc2093_prepare_linear(sensor) && hdr == 5);
    busy = false;
    assert(gc2093_prepare_linear(sensor) && hdr == 0 && writes == 1);
    assert(gc2093_prepare_linear(sensor) && writes == 1);
    assert(gc_select("window", false, 1280, 720, all) == &window);
    assert(!gc_select("window", false, 1920, 1080, all));
    assert(!gc_select("window", true, 320, 240, all));
    assert(!gc_select("full", false, 320, 240, all));
    assert(!gc_select("480p126", false, 640, 482, all));
    assert(!gc_select("720p90", true, 320, 240, all));
    assert(gc_select("window", false, 320, 240, [](const SensorWindow& m) { return m.height == 720; }) == &window);
    for (const auto& w : gc_windows) {
        FakePad candidate;
        candidate.rate = w.fps;
        assert(gc2093_mode(std::ref(candidate), w, true));
        assert(candidate.width == w.width && candidate.height == w.height);
        assert(gc2093_mode(std::ref(candidate), w, false));
        assert(gc2093_cadence(1000, 1000 + 12000000 / w.fps, 12, w.fps));
        assert(!gc2093_cadence(1000, 201000, 12, w.fps));
        assert(gc2093_mode(std::ref(candidate), gc_full, true));
        assert(candidate.width == 1920 && candidate.height == 1080);
    }
    assert(gc2093_cadence(1000000, 1133334, 12, 90));
    assert(!gc2093_cadence(1000000, 1200000, 12, 90));
    assert(!gc2093_cadence(1000000, 1100000, 12, 90));
    assert(!gc2093_cadence(1000000, 1000000, 12, 90));
    assert(!gc2093_cadence(0, 133333, 12, 90));
    FakePad pad;
    auto io = std::ref(pad);
    assert(!gc2093_mode(io, window, false) && !pad.writes);
    pad.reject_try = true;
    assert(!gc2093_mode(io, window, true) && !pad.writes);
    pad.reject_try = false;
    pad.reject_active = true;
    assert(!gc2093_mode(io, window, true) && pad.writes == 1);
    pad.reject_active = false;
    pad.ignore_set = true;
    assert(!gc2093_mode(io, window, true) && pad.writes == 2);
    pad.ignore_set = false;
    assert(gc2093_mode(io, window, true) && pad.width == 1280);
    pad.rate = 60;
    assert(!gc2093_mode(io, window, false));
    pad.rate = 90;
    pad.code = MEDIA_BUS_FMT_SBGGR10_1X10;
    assert(!gc2093_mode(io, window, false));
    pad.code = MEDIA_BUS_FMT_SRGGB10_1X10;
    assert(gc2093_mode(io, window, false));
    assert(gc2093_mode(io, gc_full, true) && pad.width == 1920 && pad.writes == 4);
    if (argc > 1) {
        assert(argc == 3 || argc == 4);
        if (argc == 4) {
            for (const auto& m : gc_windows)
                for (const auto& other : gc_windows)
                    assert(gc2093_window_iq(std::string(argv[3]) + "/" + m.name + "/", other)
                           == (&m == &other));
        }
        assert(gc2093_window_iq(std::string(argv[1]) + "/", window));
        assert(!gc2093_window_iq(std::string(argv[2]) + "/", window));
    }
    std::puts("PASS GC2093 TRY/ACTIVE refusal, ignored writes, phase, interval, restore and IQ");
}
