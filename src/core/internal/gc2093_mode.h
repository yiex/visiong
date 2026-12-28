// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "common/internal/runtime_digest.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <linux/media-bus-format.h>
#include <linux/v4l2-subdev.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>

namespace visiong::camera {

struct SensorWindow {
    const char* name;
    unsigned width, height, fps;
    const char* digest;
    const char* iq_env;
    int auto_width, auto_height;
};

// Match square plans before the landscape profiles. A mixed pair must fit
// the same input window in both axes.
inline constexpr SensorWindow gc_windows[] = {
    {"640x640p105", 640, 640, 105,
     "c2c90fccdcece871c758ac56035510d0f932aeea32486e77ada3046175508cd9",
     "VISIONG_GC2093_IQ_640X640", 640, 640},
    {"480p126", 640, 480, 126,
     "37c51ed7cdea628b5f021d94094b21891cf8c9c63c89f44ea4a3743c2379c024",
     "VISIONG_GC2093_IQ_480P", 320, 240},
    {"540p120", 960, 540, 120,
     "46780e2ccd6590663df6e22984c29f0c4ba16f7fdfcfc5af896acf992c29127e",
     "VISIONG_GC2093_IQ_540P", 640, 480},
    {"720p90", 1280, 720, 90,
     "a89cbfc9ce8ae9fc5034b71f915c2c21d8a34baf42338c457110b402d1bc969b",
     "VISIONG_GC2093_IQ_720P", 1280, 720},
};
inline constexpr SensorWindow gc_full{"full", 1920, 1080, 60, nullptr, nullptr, 1920, 1080};

inline const SensorWindow* gc_window(const std::string& name) {
    for (const auto& mode : gc_windows) if (name == mode.name) return &mode;
    return nullptr;
}

template<class Ready>
inline const SensorWindow* gc_select(const std::string& policy, bool hdr, int w, int h, Ready ready) {
    // A smaller ISP output does not grant permission to discard sensor pixels.
    // GC2093's high-rate modes read a window (centered unless explicitly moved).
    if (hdr || policy == "auto" || policy == "full" || w <= 0 || h <= 0) return nullptr;
    for (const auto& mode : gc_windows) {
        if (policy == "window") {
            if (mode.width == mode.height && w != h) continue;
            if (w > mode.auto_width || h > mode.auto_height) continue;
        } else if (policy != mode.name || unsigned(w) > mode.width || unsigned(h) > mode.height) {
            continue;
        }
        if (ready(mode)) return &mode;
    }
    return nullptr;
}

inline bool gc2093_window_iq(const std::string& dir, const SensorWindow& mode) {
    if (!mode.digest) return false;
    // The SDK uses the same basename for both resolutions. A second copy of
    // the 1080p tuning is the same length as this resampled one.
    const std::string stem = dir + "gc2093_SIDA209300461_60IRC_F20";
    if (::access((stem + ".json").c_str(), F_OK) == 0) return false;
    std::ifstream file(stem + ".bin", std::ios::binary | std::ios::ate);
    constexpr size_t length = 267796;
    if (!file || file.tellg() != std::streamoff(length)) return false;
    std::vector<uint8_t> bytes(length);
    file.seekg(0);
    return file.read(reinterpret_cast<char*>(bytes.data()), length) &&
           runtime_digest::sha256_hex(std::move(bytes)) == mode.digest;
}

inline int gc2093_fd(const char* sensor) {
    const char* sys = "/sys/class/video4linux/";
    std::unique_ptr<DIR, int(*)(DIR*)> dir(::opendir(sys), ::closedir);
    if (!dir) return -1;
    while (const auto* item = ::readdir(dir.get())) {
        if (std::strncmp(item->d_name, "v4l-subdev", 10)) continue;
        std::ifstream input(std::string(sys) + item->d_name + "/name");
        std::string name;
        if (std::getline(input, name) && name == sensor)
            return ::open((std::string("/dev/") + item->d_name).c_str(), O_RDWR | O_CLOEXEC);
    }
    return -1;
}

struct SensorIo {
    int fd;
    bool operator()(unsigned long cmd, void* arg) const {
        int ret;
        do { ret = ::ioctl(fd, cmd, arg); } while (ret < 0 && errno == EINTR);
        return ret == 0;
    }
};

// The GC2093 has a single source pad. TRY must leave ACTIVE unchanged.
// Confirm both the negotiated Bayer format and the *driver's* interval;
// these are separate from measuring actual ISP timestamps once streaming.
template<class Io>
bool gc2093_mode(Io io, const SensorWindow& mode, bool select) {
    const unsigned width = mode.width;
    const unsigned height = mode.height;
    const auto matches = [&](const v4l2_subdev_format& f) {
        return f.format.width == width && f.format.height == height &&
               f.format.code == MEDIA_BUS_FMT_SRGGB10_1X10;
    };
    v4l2_subdev_format fmt{};
    fmt.which = V4L2_SUBDEV_FORMAT_ACTIVE;
    if (!io(VIDIOC_SUBDEV_G_FMT, &fmt)) return false;
    if (!matches(fmt)) {
        if (!select) return false;
        fmt = {};
        fmt.which = V4L2_SUBDEV_FORMAT_TRY;
        fmt.format.width = width;
        fmt.format.height = height;
        fmt.format.code = MEDIA_BUS_FMT_SRGGB10_1X10;
        fmt.format.field = V4L2_FIELD_NONE;
        if (!io(VIDIOC_SUBDEV_S_FMT, &fmt) || !matches(fmt)) return false;
        fmt.which = V4L2_SUBDEV_FORMAT_ACTIVE;
        if (!io(VIDIOC_SUBDEV_S_FMT, &fmt) || !matches(fmt)) return false;
        fmt = {};
        fmt.which = V4L2_SUBDEV_FORMAT_ACTIVE;
        if (!io(VIDIOC_SUBDEV_G_FMT, &fmt) || !matches(fmt)) return false;
    }
    if (!mode.digest) return true;
    v4l2_subdev_frame_interval limit{};
    return io(VIDIOC_SUBDEV_G_FRAME_INTERVAL, &limit) && limit.interval.numerator &&
           limit.interval.denominator == uint64_t(mode.fps) * limit.interval.numerator;
}

inline bool gc2093_cadence(uint64_t start_us, uint64_t end_us, uint32_t intervals, unsigned fps) {
    if (!start_us || end_us <= start_us || !intervals || !fps) return false;
    const double rate = double(intervals) * 1e6 / double(end_us - start_us);
    return rate >= fps * 0.98 && rate <= fps * 1.02;
}

// RV1106 rk-camera-module.h, packed rkmodule_hdr_cfg. The previous client
// can leave HDR active even after STREAMOFF. Switch only for a new linear
// window, while no AIQ session owns the sensor. The driver rejects EBUSY.
template<class Io>
bool gc2093_prepare_linear(Io io) {
    struct HdrConfig { uint32_t mode; uint8_t payload[132]; };
    constexpr auto get = _IOR('V', BASE_VIDIOC_PRIVATE + 4, HdrConfig);
    constexpr auto set = _IOW('V', BASE_VIDIOC_PRIVATE + 5, HdrConfig);
    HdrConfig cfg{};
    if (!io(get, &cfg)) return false;
    if (!cfg.mode) return true;
    cfg = {};
    return io(set, &cfg) && io(get, &cfg) && !cfg.mode;
}

class Gc2093Mode {
public:
    explicit Gc2093Mode(const char* sensor) : fd_(gc2093_fd(sensor)) {
        if (fd_ < 0) throw std::runtime_error("Camera: GC2093 subdevice not found.");
    }
    Gc2093Mode(const Gc2093Mode&) = delete;
    Gc2093Mode& operator=(const Gc2093Mode&) = delete;

    void select(const SensorWindow& mode) {
        if (mode.digest && !gc2093_prepare_linear(SensorIo{fd_}))
            throw std::runtime_error("Camera: GC2093 could not leave HDR before window selection.");
        restore_ = mode.digest != nullptr;
        if (!gc2093_mode(SensorIo{fd_}, mode, true))
            throw std::runtime_error("Camera: GC2093 rejected the requested mode or cadence.");
    }

    bool verify(const SensorWindow& mode) const { return gc2093_mode(SensorIo{fd_}, mode, false); }

    // Read before write. Existing center-only kernels do not implement this
    // ioctl and must never acknowledge a request for an off-center field.
    void position(const SensorWindow& mode, unsigned x, unsigned y, bool set) const {
        struct Rect { uint32_t x, y, width, height; };
        constexpr auto get_rect = _IOR('V', BASE_VIDIOC_PRIVATE + 58, Rect);
        constexpr auto set_rect = _IOW('V', BASE_VIDIOC_PRIVATE + 59, Rect);
        Rect got{}, want{x,y,mode.width,mode.height};
        SensorIo io{fd_};
        if (!io(get_rect,&got)) {
            if ((errno == ENOTTY || errno == EINVAL) &&
                x == (1920-mode.width)/2 && y == (1080-mode.height)/2) return;
            throw std::runtime_error("GC2093: driver has no sensor origin support");
        }
        if (set && (got.x != x || got.y != y)) {
            if (!io(set_rect,&want) || !io(get_rect,&got))
                throw std::runtime_error("GC2093: setting window origin failed");
        }
        if (got.x!=x || got.y!=y || got.width!=mode.width || got.height!=mode.height)
            throw std::runtime_error("GC2093: driver returned a different sensor window");
    }

    ~Gc2093Mode() {
        if (restore_ && !gc2093_mode(SensorIo{fd_}, gc_full, true))
            std::fprintf(stderr, "Camera: could not restore the full GC2093 mode\n");
        ::close(fd_);
    }
private:
    int fd_;
    bool restore_ = false;
};

} // namespace visiong::camera
