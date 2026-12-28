// SPDX-License-Identifier: LGPL-3.0-or-later
#include "visiong/core/Camera.h"
#include "visiong/core/BufferStateMachine.h"
#include "visiong/modules/ISPController.h"
#include "visiong/core/RgaHelper.h"
#include "im2d.hpp"
#include "rk_mpi_mb.h"
#include "rk_mpi_mmz.h"
#include "rk_mpi_sys.h"
#include "visiong/common/pixel_format.h"
#include "common/internal/string_utils.h"
#include "core/internal/log_filter.h"
#include "core/internal/isp_crop.h"
#include "core/internal/capture_cadence.h"
#include "core/internal/camera_queue.h"
#include "core/internal/gc2093_mode.h"
#include "core/internal/gc2093_iq.h"
#include "core/internal/logger.h"
#include "core/internal/runtime_init.h"

#include <array>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <numeric>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <mutex>
#include <stdio.h>
#include <unistd.h>
#include <vector>

// V4L2 and AIQ headers / V4L2 与 AIQ 相关头文件。
#include "rk_aiq_algo_des.h"
#include "rk_aiq_user_api2_sysctl.h"
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

namespace {

ISPController& require_isp_controller(const std::unique_ptr<ISPController>& controller,
                                      const char* method_name) {
    if (!controller) {
        throw std::runtime_error(std::string(method_name) +
                                 ": camera is not initialized or ISP controller is unavailable.");
    }
    return *controller;
}

std::string normalize_camera_format_token(const std::string& format) {
    const std::string key = visiong::to_lower_copy(format);
    if (key == "nv12" || key == "yuv420sp" || key == "yuv420") {
        return "yuv";
    }
    if (key == "nv21" || key == "yuv420sp_vu") return "nv21";
    if (key == "rgb888") {
        return "rgb";
    }
    if (key == "bgr888") {
        return "bgr";
    }
    if (key == "gray8") {
        return "gray";
    }
    return format;
}

struct CameraCropMode {
    enum class Strategy {
        Auto,
        FixedAspect,
        Off,
    };

    Strategy strategy = Strategy::Auto;
    double aspect_ratio = 0.0;
    std::string label = "auto";
};

struct CaptureGeometry {
    int width;
    int height;
};

struct CameraResolutionCaps {
    int max_width = 0;
    int max_height = 0;
    std::string ratio_label = "unknown";
    std::string source = "unknown";

    bool is_valid() const {
        return max_width > 0 && max_height > 0;
    }
};

struct CameraIspPath {
    std::string label = "main";
    std::string device_path = "/dev/video11";
};

std::string trim_copy(const std::string& value);

CameraCropMode parse_camera_crop_mode(const std::string& crop_mode);
CameraCropMode resolve_camera_crop_mode(const CameraCropMode& requested_mode,
                                        const CameraResolutionCaps& sensor_caps);
CameraResolutionCaps probe_camera_resolution_caps(const char* devpath);
CameraResolutionCaps probe_camera_system_resolution_caps();

struct CameraGeometryPlan {
    int target_width = 0;
    int target_height = 0;
    int capture_width = 0;
    int capture_height = 0;
};

CameraGeometryPlan build_camera_geometry_plan(int user_width,
                                              int user_height,
                                              const CameraCropMode& crop_mode,
                                              const CameraResolutionCaps& sensor_caps);

CameraIspPath resolve_camera_isp_path(const std::string& requested_path) {
    std::string key = visiong::to_lower_copy(trim_copy(requested_path));
    if (key.empty() || key == "default" || key == "auto") {
        key = "main";
    }

    if (key.rfind("/dev/video", 0) == 0) {
        return {key, key};
    }
    if (key == "main" || key == "mainpath" || key == "rkisp_mainpath" || key == "0") {
        return {"main", "/dev/video11"};
    }
    if (key == "self" || key == "sub" || key == "selfpath" || key == "rkisp_selfpath" || key == "1") {
        return {"self", "/dev/video12"};
    }
    if (key == "bypass" || key == "bypasspath" || key == "rkisp_bypasspath" || key == "2") {
        return {"bypass", "/dev/video13"};
    }
    if (key == "main4x4" || key == "main_4x4" || key == "mainpath_4x4" ||
        key == "rkisp_mainpath_4x4sampling") {
        return {"main4x4", "/dev/video14"};
    }
    if (key == "bypass4x4" || key == "bypass_4x4" || key == "bypasspath_4x4" ||
        key == "rkisp_bypasspath_4x4sampling") {
        return {"bypass4x4", "/dev/video15"};
    }
    if (key == "luma" || key == "lumapath" || key == "rkisp_lumapath") {
        return {"luma", "/dev/video16"};
    }

    throw std::invalid_argument("Invalid isp_path '" + requested_path +
                                "'. Use 'main', 'self', 'bypass', 'main4x4', 'bypass4x4', "
                                "'luma', or an explicit /dev/videoN path.");
}

std::string choose_camera_isp_path(int target_width,
                                   int target_height,
                                   const std::string& crop_mode,
                                   const std::string& requested_path,
                                   const std::string& excluded_device_path = std::string()) {
    const std::string requested_key = visiong::to_lower_copy(trim_copy(requested_path));
    if (!requested_key.empty() && requested_key != "auto" && requested_key != "default") {
        return requested_path;
    }

    const CameraCropMode requested_crop_mode =
        parse_camera_crop_mode(crop_mode.empty() ? std::string("auto") : crop_mode);
    const std::array<std::string, 3> candidates = {"self", "bypass", "main"};
    std::string best_path;
    std::string unknown_fallback_path;
    long long best_area = std::numeric_limits<long long>::max();

    for (const auto& candidate : candidates) {
        const CameraIspPath resolved = resolve_camera_isp_path(candidate);
        if (!excluded_device_path.empty() && resolved.device_path == excluded_device_path) {
            continue;
        }
        const CameraResolutionCaps caps = probe_camera_resolution_caps(resolved.device_path.c_str());
        if (!caps.is_valid()) {
            if (unknown_fallback_path.empty()) {
                unknown_fallback_path = candidate;
            }
            continue;
        }
        const CameraCropMode resolved_crop_mode = resolve_camera_crop_mode(requested_crop_mode, caps);
        try {
            (void)build_camera_geometry_plan(target_width, target_height, resolved_crop_mode, caps);
            const long long area = static_cast<long long>(caps.max_width) * caps.max_height;
            if (area < best_area) {
                best_area = area;
                best_path = candidate;
            }
        } catch (const std::exception&) {
        }
    }

    if (!best_path.empty()) {
        return best_path;
    }
    if (!excluded_device_path.empty() && !unknown_fallback_path.empty()) {
        return unknown_fallback_path;
    }
    return excluded_device_path.empty() ? std::string("main") : std::string("self");
}

int align_up(int value, int alignment) {
    if (alignment <= 0) {
        return value;
    }
    return ((value + alignment - 1) / alignment) * alignment;
}

int align_even(int value) {
    return (value + 1) & ~1;
}

std::string trim_copy(const std::string& value) {
    const auto begin = std::find_if_not(value.begin(), value.end(),
                                        [](unsigned char c) { return std::isspace(c) != 0; });
    const auto end = std::find_if_not(value.rbegin(), value.rend(),
                                      [](unsigned char c) { return std::isspace(c) != 0; })
                         .base();
    if (begin >= end) {
        return std::string();
    }
    return std::string(begin, end);
}

std::string compact_token(const std::string& value) {
    std::string out;
    out.reserve(value.size());
    for (unsigned char ch : value) {
        if (!std::isspace(ch)) {
            out.push_back(static_cast<char>(ch));
        }
    }
    return out;
}

bool parse_positive_double(const std::string& token, double* value_out) {
    if (!value_out || token.empty()) {
        return false;
    }

    char* end_ptr = nullptr;
    errno = 0;
    const double parsed = std::strtod(token.c_str(), &end_ptr);
    if (errno != 0 || end_ptr == token.c_str() || *end_ptr != '\0' || parsed <= 0.0) {
        return false;
    }

    *value_out = parsed;
    return true;
}

bool is_decimal_integer_token(const std::string& token) {
    return !token.empty() &&
           std::all_of(token.begin(), token.end(),
                       [](unsigned char c) { return std::isdigit(c) != 0; });
}

std::string make_ratio_label_from_dimensions(int width, int height) {
    if (width <= 0 || height <= 0) {
        return "unknown";
    }
    const int divisor = std::gcd(width, height);
    std::ostringstream oss;
    oss << (width / divisor) << ':' << (height / divisor);
    return oss.str();
}

bool parse_ratio_expression(const std::string& token,
                            double* aspect_ratio_out,
                            std::string* label_out) {
    if (!aspect_ratio_out || !label_out) {
        return false;
    }

    const std::string compact = compact_token(token);
    if (compact.empty()) {
        return false;
    }

    const std::size_t separator_pos = compact.find_first_of(":xX/");
    if (separator_pos == std::string::npos || separator_pos == 0 || separator_pos + 1 >= compact.size()) {
        return false;
    }

    const std::string lhs_token = compact.substr(0, separator_pos);
    const std::string rhs_token = compact.substr(separator_pos + 1);
    double lhs = 0.0;
    double rhs = 0.0;
    if (!parse_positive_double(lhs_token, &lhs) || !parse_positive_double(rhs_token, &rhs)) {
        return false;
    }

    *aspect_ratio_out = lhs / rhs;
    if (is_decimal_integer_token(lhs_token) && is_decimal_integer_token(rhs_token)) {
        *label_out = make_ratio_label_from_dimensions(std::stoi(lhs_token), std::stoi(rhs_token));
    } else {
        *label_out = lhs_token + ":" + rhs_token;
    }
    return true;
}

CameraCropMode parse_camera_crop_mode(const std::string& crop_mode) {
    const std::string token = trim_copy(crop_mode);
    const std::string key = visiong::to_lower_copy(token);

    if (token.empty() || key == "auto" || key == "default" || key == "native" || key == "sensor" ||
        key == "sensor_max" || key == "max" || key == "on" || key == "true" || key == "enabled") {
        return {CameraCropMode::Strategy::Auto, 0.0, "auto"};
    }
    if (key == "off" || key == "none" || key == "false" || key == "disabled" || key == "0") {
        return {CameraCropMode::Strategy::Off, 0.0, "off"};
    }

    double aspect_ratio = 0.0;
    std::string ratio_label;
    if (parse_ratio_expression(token, &aspect_ratio, &ratio_label)) {
        return {CameraCropMode::Strategy::FixedAspect, aspect_ratio, ratio_label};
    }

    throw std::invalid_argument("Invalid crop mode '" + crop_mode +
                                "'. Use 'auto', 'off', or a ratio such as '16:9', '4:3', '1:1', or '3:2'.");
}

CameraCropMode resolve_camera_crop_mode(const CameraCropMode& requested_mode,
                                        const CameraResolutionCaps& sensor_caps) {
    if (requested_mode.strategy == CameraCropMode::Strategy::Off) {
        return requested_mode;
    }
    if (requested_mode.strategy == CameraCropMode::Strategy::FixedAspect && requested_mode.aspect_ratio > 0.0) {
        return requested_mode;
    }
    if (sensor_caps.is_valid()) {
        return {CameraCropMode::Strategy::FixedAspect,
                static_cast<double>(sensor_caps.max_width) / static_cast<double>(sensor_caps.max_height),
                std::string("auto(") + sensor_caps.ratio_label + ')'};
    }
    return {CameraCropMode::Strategy::FixedAspect, 16.0 / 9.0, "auto(16:9)"};
}

CaptureGeometry compute_capture_geometry(int target_width,
                                         int target_height,
                                         const CameraCropMode& crop_mode) {
    if (crop_mode.strategy == CameraCropMode::Strategy::Off || crop_mode.aspect_ratio <= 0.0) {
        return {align_up(target_width, 16), align_even(target_height)};
    }

    const double aspect_ratio = crop_mode.aspect_ratio;
    int capture_width = align_up(target_width, 16);
    int capture_height = align_even(
        static_cast<int>(std::ceil(static_cast<double>(capture_width) / aspect_ratio)));

    if (capture_height < target_height) {
        capture_height = align_even(target_height);
        capture_width = align_up(
            static_cast<int>(std::ceil(static_cast<double>(capture_height) * aspect_ratio)), 16);
    }

    return {capture_width, capture_height};
}

bool should_center_crop(const CameraCropMode& crop_mode,
                        int capture_width,
                        int capture_height,
                        int target_width,
                        int target_height) {
    return crop_mode.strategy != CameraCropMode::Strategy::Off && capture_width >= target_width &&
           capture_height >= target_height &&
           (capture_width != target_width || capture_height != target_height);
}

unsigned int camera_device_capabilities(const v4l2_capability& caps) {
    if (caps.capabilities & V4L2_CAP_DEVICE_CAPS) {
        return caps.device_caps;
    }
    return caps.capabilities;
}

v4l2_buf_type select_capture_buffer_type(unsigned int capabilities) {
    if (capabilities & V4L2_CAP_VIDEO_CAPTURE_MPLANE) {
        return V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    }
    if (capabilities & V4L2_CAP_VIDEO_CAPTURE) {
        return V4L2_BUF_TYPE_VIDEO_CAPTURE;
    }
    return static_cast<v4l2_buf_type>(0);
}

void set_v4l2_format_request(v4l2_format* fmt,
                             v4l2_buf_type buf_type,
                             __u32 width,
                             __u32 height,
                             __u32 pixel_format) {
    std::memset(fmt, 0, sizeof(*fmt));
    fmt->type = buf_type;
    if (buf_type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
        fmt->fmt.pix_mp.width = width;
        fmt->fmt.pix_mp.height = height;
        fmt->fmt.pix_mp.pixelformat = pixel_format;
        fmt->fmt.pix_mp.field = V4L2_FIELD_NONE;
    } else {
        fmt->fmt.pix.width = width;
        fmt->fmt.pix.height = height;
        fmt->fmt.pix.pixelformat = pixel_format;
        fmt->fmt.pix.field = V4L2_FIELD_NONE;
    }
}

int v4l2_format_width(const v4l2_format& fmt, v4l2_buf_type buf_type) {
    return (buf_type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) ? static_cast<int>(fmt.fmt.pix_mp.width)
                                                            : static_cast<int>(fmt.fmt.pix.width);
}

int v4l2_format_height(const v4l2_format& fmt, v4l2_buf_type buf_type) {
    return (buf_type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) ? static_cast<int>(fmt.fmt.pix_mp.height)
                                                            : static_cast<int>(fmt.fmt.pix.height);
}

void update_resolution_caps(CameraResolutionCaps* caps,
                            int width,
                            int height,
                            const std::string& source_label) {
    if (!caps || width <= 0 || height <= 0) {
        return;
    }

    const long long candidate_area = static_cast<long long>(width) * height;
    const long long current_area = static_cast<long long>(caps->max_width) * caps->max_height;
    if (!caps->is_valid() || candidate_area > current_area ||
        (candidate_area == current_area && width > caps->max_width)) {
        caps->max_width = width;
        caps->max_height = height;
        caps->ratio_label = make_ratio_label_from_dimensions(width, height);
        caps->source = source_label;
    }
}

bool enumerate_frame_sizes_for_format(int fd,
                                      __u32 pixel_format,
                                      CameraResolutionCaps* caps,
                                      const std::string& source_label) {
    bool got_any = false;
    for (__u32 index = 0;; ++index) {
        v4l2_frmsizeenum frame_size;
        std::memset(&frame_size, 0, sizeof(frame_size));
        frame_size.index = index;
        frame_size.pixel_format = pixel_format;
        if (ioctl(fd, VIDIOC_ENUM_FRAMESIZES, &frame_size) < 0) {
            break;
        }

        got_any = true;
        if (frame_size.type == V4L2_FRMSIZE_TYPE_DISCRETE) {
            update_resolution_caps(caps,
                                   static_cast<int>(frame_size.discrete.width),
                                   static_cast<int>(frame_size.discrete.height),
                                   source_label);
            continue;
        }

        if (frame_size.type == V4L2_FRMSIZE_TYPE_STEPWISE ||
            frame_size.type == V4L2_FRMSIZE_TYPE_CONTINUOUS) {
            update_resolution_caps(caps,
                                   static_cast<int>(frame_size.stepwise.max_width),
                                   static_cast<int>(frame_size.stepwise.max_height),
                                   source_label);
            break;
        }
    }
    return got_any;
}

CameraResolutionCaps probe_camera_resolution_caps(const char* devpath) {
    CameraResolutionCaps caps;
    const int fd = ::open(devpath, O_RDWR | O_NONBLOCK | O_CLOEXEC, 0);
    if (fd < 0) {
        return caps;
    }

    v4l2_capability device_caps;
    std::memset(&device_caps, 0, sizeof(device_caps));
    if (ioctl(fd, VIDIOC_QUERYCAP, &device_caps) < 0) {
        ::close(fd);
        return caps;
    }

    const unsigned int capabilities = camera_device_capabilities(device_caps);
    const v4l2_buf_type buf_type = select_capture_buffer_type(capabilities);
    if (buf_type == static_cast<v4l2_buf_type>(0)) {
        ::close(fd);
        return caps;
    }

    bool enumerated = enumerate_frame_sizes_for_format(fd,
                                                       V4L2_PIX_FMT_NV12,
                                                       &caps,
                                                       "VIDIOC_ENUM_FRAMESIZES(NV12)");

    if (!enumerated || !caps.is_valid()) {
        for (__u32 index = 0;; ++index) {
            v4l2_fmtdesc format_desc;
            std::memset(&format_desc, 0, sizeof(format_desc));
            format_desc.index = index;
            format_desc.type = buf_type;
            if (ioctl(fd, VIDIOC_ENUM_FMT, &format_desc) < 0) {
                break;
            }
            enumerated |= enumerate_frame_sizes_for_format(
                fd,
                format_desc.pixelformat,
                &caps,
                std::string("VIDIOC_ENUM_FRAMESIZES(") +
                    reinterpret_cast<const char*>(format_desc.description) + ')');
        }
    }

    if (!caps.is_valid()) {
        v4l2_format current_format;
        std::memset(&current_format, 0, sizeof(current_format));
        current_format.type = buf_type;
        if (ioctl(fd, VIDIOC_G_FMT, &current_format) == 0) {
            update_resolution_caps(&caps,
                                   v4l2_format_width(current_format, buf_type),
                                   v4l2_format_height(current_format, buf_type),
                                   "VIDIOC_G_FMT");
        }
    }

    if (!caps.is_valid()) {
        v4l2_format probe_format;
        set_v4l2_format_request(&probe_format, buf_type, 8192, 8192, V4L2_PIX_FMT_NV12);
        if (ioctl(fd, VIDIOC_TRY_FMT, &probe_format) == 0) {
            update_resolution_caps(&caps,
                                   v4l2_format_width(probe_format, buf_type),
                                   v4l2_format_height(probe_format, buf_type),
                                   "VIDIOC_TRY_FMT probe");
        }
    }

    ::close(fd);
    return caps;
}

CameraResolutionCaps probe_camera_system_resolution_caps() {
    CameraResolutionCaps best_caps;
    const std::array<std::string, 3> candidates = {"main", "self", "bypass"};
    for (const auto& candidate : candidates) {
        const CameraIspPath resolved = resolve_camera_isp_path(candidate);
        const CameraResolutionCaps caps = probe_camera_resolution_caps(resolved.device_path.c_str());
        if (!caps.is_valid()) {
            continue;
        }
        if (!best_caps.is_valid() ||
            static_cast<long long>(caps.max_width) * caps.max_height >
                static_cast<long long>(best_caps.max_width) * best_caps.max_height) {
            best_caps = caps;
        }
    }
    return best_caps;
}

[[noreturn]] void throw_camera_geometry_limit_error(int requested_width,
                                                    int requested_height,
                                                    int aligned_width,
                                                    int aligned_height,
                                                    const CameraCropMode& crop_mode,
                                                    const CaptureGeometry& capture,
                                                    const CameraResolutionCaps& sensor_caps) {
    std::ostringstream oss;
    oss << "Requested camera size " << requested_width << 'x' << requested_height
        << " (aligned " << aligned_width << 'x' << aligned_height << ')';
    if (crop_mode.strategy == CameraCropMode::Strategy::Off) {
        oss << " exceeds the sensor limit " << sensor_caps.max_width << 'x' << sensor_caps.max_height;
    } else {
        oss << " with crop_mode " << crop_mode.label << " requires capture " << capture.width << 'x'
            << capture.height << ", but the sensor limit is " << sensor_caps.max_width << 'x'
            << sensor_caps.max_height;
    }
    oss << ". Use a smaller resolution that fits within the probed camera maximum.";
    throw std::invalid_argument(oss.str());
}

CameraGeometryPlan build_camera_geometry_plan(int user_width,
                                              int user_height,
                                              const CameraCropMode& crop_mode,
                                              const CameraResolutionCaps& sensor_caps) {
    CameraGeometryPlan plan;
    plan.target_width = std::max(16, align_up(user_width, 16));
    plan.target_height = std::max(2, align_even(user_height));

    CaptureGeometry capture = compute_capture_geometry(plan.target_width, plan.target_height, crop_mode);
    if (sensor_caps.is_valid() &&
        (plan.target_width > sensor_caps.max_width || plan.target_height > sensor_caps.max_height ||
         capture.width > sensor_caps.max_width || capture.height > sensor_caps.max_height)) {
        throw_camera_geometry_limit_error(user_width,
                                          user_height,
                                          plan.target_width,
                                          plan.target_height,
                                          crop_mode,
                                          capture,
                                          sensor_caps);
    }

    plan.capture_width = capture.width;
    plan.capture_height = capture.height;
    return plan;
}
} // namespace

// The MPI runtime is also used by VENC, IVE and frames retained after camera
// shutdown. Do not invalidate those users when the last Camera object dies.
bool visiong_init_sys_if_needed() {
    struct Runtime {
        std::mutex mutex;
        bool ready = false;
        ~Runtime() { if (ready) RK_MPI_SYS_Exit(); }
    };
    static Runtime runtime;
    std::lock_guard<std::mutex> lock(runtime.mutex);
    if (!runtime.ready) runtime.ready = RK_MPI_SYS_Init() == RK_SUCCESS;
    return runtime.ready;
}

namespace {

// The sensor mode belongs to a shared AIQ session, not an individual output.
using visiong::camera::SensorWindow;
using visiong::camera::gc_full;
using visiong::camera::gc_windows;
using visiong::camera::gc_window;

struct SensorProfile {
    int width = 0;
    int height = 0;
    int max_fps = 0;
    const SensorWindow* window = nullptr;
    std::string iq_dir;
    std::array<int,2> origin{};

    void describe(CameraCaptureInfo& info) const {
        info.sensor_mode = window ? window->name : "full";
        info.sensor_width = width;
        info.sensor_height = height;
        info.sensor_max_fps = max_fps;
    }
};

bool has_mode(const rk_aiq_sensor_info_t& sensor, const SensorWindow& w) {
    for (int i = 0; i < sensor.num && i < SUPPORT_FMT_MAX; ++i) {
        const auto& m = sensor.support_fmt[i];
        if (!m.hdr_mode && m.width == int(w.width) && m.height == int(w.height) && m.fps == int(w.fps))
            return true;
    }
    return false;
}

bool has_gc2093_window(const rk_aiq_sensor_info_t& sensor) {
    if (!std::strstr(sensor.sensor_name, "_gc2093 ") || !has_mode(sensor, gc_full)) return false;
    for (const auto& w : gc_windows) if (has_mode(sensor, w)) return true;
    return false;
}

std::string window_dir(const SensorWindow& w, const char* base) {
    const char* custom = std::getenv(w.iq_env);
    std::string dir = custom && *custom ? custom : std::string(base) + w.name;
    if (dir.back() != '/') dir += '/';
    return dir;
}

SensorProfile select_sensor_profile(const rk_aiq_sensor_info_t& sensor, int width, int height,
                                    const char* iq_dir, bool hdr, const std::string& policy,
                                    int target_width, int target_height) {
    SensorProfile profile{width, height, 0, nullptr, iq_dir};
    for (int i = 0; i < sensor.num && i < SUPPORT_FMT_MAX; ++i) {
        const auto& fmt = sensor.support_fmt[i];
        if (fmt.width == width && fmt.height == height && bool(fmt.hdr_mode) == hdr)
            profile.max_fps = std::max(profile.max_fps, int(fmt.fps));
    }
    if (has_gc2093_window(sensor)) {
        const auto* w = visiong::camera::gc_select(policy, hdr, target_width, target_height,
            [&](const SensorWindow& candidate) {
                return has_mode(sensor, candidate) &&
                       visiong::camera::gc2093_window_iq(window_dir(candidate, iq_dir), candidate);
            });
        if (w) return {int(w->width), int(w->height), int(w->fps), w, window_dir(*w, iq_dir)};
    }
    if (gc_window(policy))
        throw std::runtime_error("GC2093 window needs matching linear driver, IQ, and output dimensions.");
    return profile;
}

// RKISP v3.2 UAPI (linux/rk-isp2-config.h). Horizontal mirror is global,
// vertical reversal lives in each output's memory writer. Neither changes
// the sensor Bayer order or the HDR exposure pair.
struct IspOrientation { uint8_t mirror; uint8_t flip; };
static_assert(sizeof(IspOrientation) == 2);
constexpr auto get_mf = _IOR('V', BASE_VIDIOC_PRIVATE + 105, IspOrientation);
constexpr auto set_mf = _IOW('V', BASE_VIDIOC_PRIVATE + 106, IspOrientation);

bool write_orientation(int fd, IspOrientation desired) {
    IspOrientation actual{};
    return ioctl(fd, set_mf, &desired) == 0 && ioctl(fd, get_mf, &actual) == 0 &&
           actual.mirror == desired.mirror && actual.flip == desired.flip;
}

struct SharedAiqState {
    bool gc2093 = false;
    bool use_isp_flip = false;
    IspOrientation orientation{};
    std::vector<int> outputs;
    std::atomic<uint64_t> orientation_epoch{0};
    SensorProfile profile;
    std::unique_ptr<visiong::camera::Gc2093Mode> sensor;
    std::mutex mutex;
    rk_aiq_sys_ctx_t* ctx = nullptr;
    int ref_count = 0;
    bool prepared = false;
    bool started = false;
    rk_aiq_working_mode_t wdr_mode = RK_AIQ_WORKING_MODE_NORMAL;
};

SharedAiqState g_shared_aiq;

void reset_shared_aiq_state_locked() {
    g_shared_aiq.ctx = nullptr;
    g_shared_aiq.ref_count = 0;
    g_shared_aiq.prepared = false;
    g_shared_aiq.started = false;
    g_shared_aiq.profile = {};
    g_shared_aiq.gc2093 = false;
    g_shared_aiq.use_isp_flip = false;
    g_shared_aiq.orientation = {};
    g_shared_aiq.outputs.clear();
    g_shared_aiq.sensor.reset();
    g_shared_aiq.wdr_mode = RK_AIQ_WORKING_MODE_NORMAL;
}

class SharedAiqLease {
  public:
    explicit SharedAiqLease(rk_aiq_sys_ctx_t* ctx) : m_ctx(ctx) {}
    ~SharedAiqLease() {
        std::lock_guard<std::mutex> lock(g_shared_aiq.mutex);
        if (g_shared_aiq.ref_count > 0) {
            --g_shared_aiq.ref_count;
        }
        if (g_shared_aiq.ref_count == 0 && g_shared_aiq.ctx) {
            if (g_shared_aiq.started) {
                rk_aiq_uapi2_sysctl_stop(g_shared_aiq.ctx, false);
            }
            rk_aiq_uapi2_sysctl_deinit(g_shared_aiq.ctx);
            reset_shared_aiq_state_locked();
        }
    }

    SharedAiqLease(const SharedAiqLease&) = delete;
    SharedAiqLease& operator=(const SharedAiqLease&) = delete;

    rk_aiq_sys_ctx_t* get() const { return m_ctx; }

    int start_if_needed(bool& first) {
        first = false;
        std::lock_guard<std::mutex> lock(g_shared_aiq.mutex);
        if (!g_shared_aiq.ctx || g_shared_aiq.ctx != m_ctx) {
            return -1;
        }
        if (g_shared_aiq.started) {
            return 0;
        }
        if (rk_aiq_uapi2_sysctl_start(g_shared_aiq.ctx) != XCAM_RETURN_NO_ERROR) {
            fprintf(stderr, "V4L2 Error: rk_aiq_uapi2_sysctl_start failed\n");
            return -1;
        }
        g_shared_aiq.started = true;
        first = true;
        return 0;
    }

  private:
    rk_aiq_sys_ctx_t* m_ctx = nullptr;
};

std::shared_ptr<SharedAiqLease> acquire_shared_aiq_session(int prepare_width,
                                                          int prepare_height,
                                                          const char* iq_file_dir,
                                                          rk_aiq_working_mode_t wdr_mode,
                                                          const std::string& policy, int width, int height,
                                                          CameraCaptureInfo& info,
                                                          CameraSensorOrigin origin,
                                                          bool window_driver_only = false) {
    std::lock_guard<std::mutex> lock(g_shared_aiq.mutex);
    if (g_shared_aiq.ctx) {
        if (window_driver_only) return {};
        if (g_shared_aiq.wdr_mode != wdr_mode) {
            throw std::runtime_error("Camera: cannot mix HDR and non-HDR cameras in one ISP session.");
        }
        const auto& profile = g_shared_aiq.profile;
        if ((origin && (!profile.window || *origin != profile.origin)) ||
            (policy != "window" && policy != (profile.window ? profile.window->name : "full")) ||
            width > profile.width || height > profile.height)
            throw std::runtime_error("Camera: incompatible shared sensor mode or output resolution.");
        profile.describe(info);
        ++g_shared_aiq.ref_count;
        return std::make_shared<SharedAiqLease>(g_shared_aiq.ctx);
    }

    rk_aiq_static_info_t metadata{};
    if (rk_aiq_uapi2_sysctl_enumStaticMetas(0, &metadata) != XCAM_RETURN_NO_ERROR ||
        !metadata.sensor_info.sensor_name[0])
        throw std::runtime_error("Camera: no sensor metadata available.");
    const bool switchable = has_gc2093_window(metadata.sensor_info);
    if (origin && !switchable)
        throw std::runtime_error("Camera: sensor_origin needs a GC2093 window driver");
    if (window_driver_only && !switchable) return {};
    // rkisp ENUM_FRAMESIZES reflects the *current* ISP input. A killed client
    // may have left the source windowed, even for a new full-frame request.
    if (switchable) {
        prepare_width = 1920;
        prepare_height = 1080;
    }
    auto profile = select_sensor_profile(metadata.sensor_info, prepare_width, prepare_height,
                                                iq_file_dir, wdr_mode != RK_AIQ_WORKING_MODE_NORMAL,
                                                policy, width, height);
    visiong::camera::LocalWindowIq scratch;
    if (profile.window) {
        const auto& w = *profile.window;
        const std::array<int,2> center{(1920 - profile.width)/2, (1080 - profile.height)/2};
        profile.origin = origin.value_or(center);
        if (profile.origin != center) {
            auto iq = visiong::camera::gc_offset_iq(iq_file_dir, profile.iq_dir, w,
                                                    profile.origin[0], profile.origin[1]);
            profile.iq_dir = scratch.create(iq);
        }
    } else if (origin) {
        throw std::runtime_error("Camera: no matching window for sensor_origin");
    }
    profile.describe(info);
    std::unique_ptr<visiong::camera::Gc2093Mode> sensor;
    if (switchable) {
        sensor = std::make_unique<visiong::camera::Gc2093Mode>(metadata.sensor_info.sensor_name);
        sensor->select(profile.window ? *profile.window : gc_full);
        if (profile.window)
            sensor->position(*profile.window, profile.origin[0], profile.origin[1], true);
    }
    rk_aiq_sys_ctx_t* ctx = rk_aiq_uapi2_sysctl_init(metadata.sensor_info.sensor_name,
                                                      profile.iq_dir.c_str(), nullptr, nullptr);
    if (!ctx) {
        throw std::runtime_error("Camera: rk_aiq_uapi2_sysctl_init failed.");
    }

    const int ret_prepare = rk_aiq_uapi2_sysctl_prepare(ctx, profile.width, profile.height, wdr_mode);

    // Keep BLS, lens correction and the rest of the sensor tuning under AIQ's
    // control. Only the downstream video node's crop and resizer are ours.

    if (ret_prepare != XCAM_RETURN_NO_ERROR || (sensor && !sensor->verify(profile.window ? *profile.window : gc_full))) {
        rk_aiq_uapi2_sysctl_deinit(ctx);
        throw std::runtime_error("Camera: rk_aiq_uapi2_sysctl_prepare failed.");
    }

    if (profile.window) {
        try {
            sensor->position(*profile.window, profile.origin[0], profile.origin[1], false);
        } catch (...) {
            rk_aiq_uapi2_sysctl_deinit(ctx);
            throw;
        }
    }
    g_shared_aiq.sensor = std::move(sensor);
    g_shared_aiq.ctx = ctx;
    g_shared_aiq.ref_count = 1;
    g_shared_aiq.prepared = true;
    g_shared_aiq.started = false;
    g_shared_aiq.gc2093 = std::strstr(metadata.sensor_info.sensor_name, "_gc2093 ") != nullptr;
    g_shared_aiq.profile = profile;
    g_shared_aiq.wdr_mode = wdr_mode;
    return std::make_shared<SharedAiqLease>(ctx);
}

}  // namespace

struct CaptureRequest {
    CameraGeometryPlan geometry;
    CameraResolutionCaps aiq;
    bool automatic;
    PIXEL_FORMAT_E output_format;
    bool prefer_isp;
    const char* iq_file_dir;
    rk_aiq_working_mode_t wdr_mode;
    std::string sensor_policy;
    CameraIspRoi isp_roi;
    int plan_width, plan_height;
    CameraSensorOrigin origin;
    bool native_565 = true;
    bool import_dma = false;
};

class CaptureV4L2 {
  public:
    enum { retry_legacy = -2, retry_export = -3, retry_565_as_yuv = -4 };
    CaptureV4L2();
    ~CaptureV4L2();
    CaptureV4L2(const CaptureV4L2&) = delete;
    CaptureV4L2& operator=(const CaptureV4L2&) = delete;

    int open_and_prepare(const std::string& device_path, const CaptureRequest& request);
    int start_streaming();
    int read_frame(ImageBuffer* out, bool latest = false);
    CameraCaptureInfo stats() const;
    void set_orientation(ISPController& aiq, bool flip, bool mirror);
    int stop_streaming();
    int close();
    int get_width() const { return cap_width; }
    int get_height() const { return cap_height; }
    rk_aiq_sys_ctx_t* get_aiq_context() const { return aiq_ctx; }
    CameraCaptureInfo info;

  private:
    int read_raw(ImageBuffer* out, bool latest);
    int configure(const v4l2_capability& caps, const CaptureRequest& request);
    rk_aiq_sys_ctx_t* aiq_ctx;
    std::shared_ptr<SharedAiqLease> aiq_lease;
    char devpath[64];
    int fd;
    v4l2_buf_type buf_type;
    bool streaming;
    uint64_t orientation_epoch = 0;
    visiong::camera::OutputSelection selection;
    visiong::camera::CaptureCadence cadence;
    PIXEL_FORMAT_E capture_format = RK_FMT_YUV420SP;
    __u32 cap_width;
    __u32 cap_height;
    uint32_t slot_bytes = 0;

    std::shared_ptr<visiong::camera::QueueState> queue;
    std::vector<std::shared_ptr<visiong::camera::CaptureSlot>> buffers;
    // Reused fallback CPU buffers for EXPBUF failure path. / 为 EXPBUF 失败路径复用的 CPU 回退缓冲区。
    std::array<std::shared_ptr<std::vector<unsigned char>>, 2> fallback_cpu_frames;
    size_t fallback_cpu_index = 0;
};

CaptureV4L2::CaptureV4L2() {
    aiq_ctx = nullptr;
    fd = -1;
    buf_type = (v4l2_buf_type)0;
    streaming = false;
    cap_width = 0;
    cap_height = 0;
}

CaptureV4L2::~CaptureV4L2() {
    close();
}

// Separate AIQ sensor preparation from each video node's final output size.
// The recovery path uses a wider YUV frame and post-capture processing.
int CaptureV4L2::configure(const v4l2_capability& caps, const CaptureRequest& request) {
    const auto& g = request.geometry;
    const bool can_crop = visiong::camera::is_isp_path(caps);
    const bool crop = g.target_width != g.capture_width || g.target_height != g.capture_height;
    const bool direct = can_crop && request.prefer_isp;
    // GREY is native on selfpath. Other outputs can expose the Y plane of
    // NV12 directly. Neither case needs a color converter or a second crop.
    const bool gray_view = direct && request.output_format == visiong::kGray8Format;
    // RVE consumes VU natively. Keep the caller's requested chroma order
    // even in the fallback geometry, or reject a driver that clamps it.
    const bool vu = request.output_format == RK_FMT_YUV420SP_VU;
    bool gray = false, rgb565 = false;
    bool want_565 = direct && request.native_565 && request.output_format == RK_FMT_RGB565;
    if (want_565) {
        // On ISP32, enabling the packed RGB writer after another path has
        // started stalls after one frame. Leave dcrop enabled and convert NV12.
        std::lock_guard<std::mutex> guard(g_shared_aiq.mutex);
        want_565 = !g_shared_aiq.started;
    }
    if (gray_view || want_565) {
        v4l2_fmtdesc desc{};
        desc.type = buf_type;
        for (; ioctl(fd, VIDIOC_ENUM_FMT, &desc) == 0; ++desc.index) {
            if (gray_view && desc.pixelformat == V4L2_PIX_FMT_GREY) { gray = true; break; }
            if (want_565 && desc.pixelformat == V4L2_PIX_FMT_RGB565) { rgb565 = true; break; }
        }
    }
    const unsigned width = direct ? g.target_width : g.capture_width;
    const unsigned height = direct ? g.target_height : g.capture_height;
    const unsigned pixel = gray ? V4L2_PIX_FMT_GREY : rgb565 ? V4L2_PIX_FMT_RGB565 :
                           (vu ? V4L2_PIX_FMT_NV21 : V4L2_PIX_FMT_NV12);
    v4l2_format fmt{};
    set_v4l2_format_request(&fmt, buf_type, width, height, pixel);
    if (ioctl(fd, VIDIOC_S_FMT, &fmt) < 0) {
        if (direct && (gray || rgb565 || crop) && errno != EBUSY) return retry_legacy;
        VISIONG_LOG_ERROR("Camera", "VIDIOC_S_FMT: " << strerror(errno));
        return -1;
    }
    const bool multi = buf_type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    cap_width = v4l2_format_width(fmt, buf_type);
    cap_height = v4l2_format_height(fmt, buf_type);
    const unsigned actual_pixel = multi ? fmt.fmt.pix_mp.pixelformat : fmt.fmt.pix.pixelformat;
    const unsigned pitch = multi ? fmt.fmt.pix_mp.plane_fmt[0].bytesperline : fmt.fmt.pix.bytesperline;
    const unsigned size = multi ? fmt.fmt.pix_mp.plane_fmt[0].sizeimage : fmt.fmt.pix.sizeimage;
    // V4L2 reports bytesperline. ImageBuffer stores stride in pixels.
    const unsigned stride = pitch ? pitch / (rgb565 ? 2u : 1u) : cap_width;
    const bool yuv = !gray && !rgb565;
    const uint64_t pixels = uint64_t(stride) * cap_height;
    if (pixels > size || (rgb565 && (pitch & 1u))) return direct ? retry_legacy : -1;
    const uint64_t bytes = pixels * (gray ? 2 : rgb565 ? 4 : 3) / 2;
    if ((multi && fmt.fmt.pix_mp.num_planes != 1) || actual_pixel != pixel ||
        !cap_width || !cap_height || stride < cap_width || (yuv && ((stride | cap_height | cap_width) & 1)) ||
        !bytes || bytes > size || bytes > std::numeric_limits<size_t>::max() ||
        (direct && (cap_width != width || cap_height != height))) {
        if (direct) return retry_legacy;
        VISIONG_LOG_ERROR("Camera", "Unusable V4L2 layout or sizeimage");
        return -1;
    }
    // rkisp_queue_setup rounds the allocation height to 16 rows, even when
    // the visible image and the start of the UV plane have no bottom padding.
    const uint64_t allocated = (uint64_t(size) + cap_height - 1) / cap_height *
                               ((uint64_t(cap_height) + 15) & ~uint64_t(15));
    if (allocated > std::numeric_limits<RK_U32>::max()) return -1;
    slot_bytes = static_cast<uint32_t>(allocated);
    capture_format = gray_view ? visiong::kGray8Format : rgb565 ? RK_FMT_RGB565 :
                     (vu ? RK_FMT_YUV420SP_VU : RK_FMT_YUV420SP);
    info.stride = static_cast<int>(stride);
    info.frame_bytes = bytes;
    info.capture_format = gray ? "GREY" : rgb565 ? "RGB565" : (vu ? "NV21" : "NV12");
    return 0;
}

static bool allocate_camera_slot(visiong::camera::CaptureSlot& slot, uint32_t bytes) {
    MB_BLK blk = MB_INVALID_HANDLE;
    if (RK_MPI_MMZ_Alloc(&blk, bytes, RK_MMZ_ALLOC_TYPE_CMA | RK_MMZ_ALLOC_CACHEABLE) != RK_SUCCESS ||
        blk == MB_INVALID_HANDLE) return false;
    slot.imported = std::shared_ptr<void>(blk, [](void* p) { RK_MPI_MMZ_Free(p); });
    slot.dma_fd = RK_MPI_MB_Handle2Fd(blk);
    slot.data = RK_MPI_MB_Handle2VirAddr(blk);
    slot.length = bytes;
    return slot.dma_fd >= 0 && slot.data && slot.data != MAP_FAILED && RK_MPI_MB_GetSize(blk) >= bytes &&
           RK_MPI_MB_Handle2PhysAddr(blk) != 0;
}

int CaptureV4L2::open_and_prepare(const std::string& device_path, const CaptureRequest& request) {
    v4l2_capability caps{};
    v4l2_requestbuffers req{};
    unsigned int device_caps = 0;
    int result = -1;
    const auto& g = request.geometry;
    const bool crop = g.target_width != g.capture_width || g.target_height != g.capture_height;
    const bool direct = request.prefer_isp && (crop || request.isp_roi);

    // 1. AIQ Init / 1. 初始化 AIQ。
    if (device_path.empty() || device_path.size() >= sizeof(devpath)) {
        // Keep detailed diagnostics on stderr for troubleshooting. / 在 stderr 保留详细诊断信息，便于排障。
        fprintf(stderr, "V4L2 Error: invalid device path '%s'\n", device_path.c_str());
        return -1;
    }

    // 2. Open V4L2 Device / 2. 打开 V4L2 设备。
    std::strncpy(devpath, device_path.c_str(), sizeof(devpath) - 1);
    devpath[sizeof(devpath) - 1] = '\0';
    fd = ::open(devpath, O_RDWR | O_NONBLOCK | O_CLOEXEC, 0);
    if (fd < 0) {
        fprintf(stderr, "V4L2 Error: open %s failed %d %s\n", devpath, errno, strerror(errno));
        goto OUT;
    }

    // 3. Configure V4L2 Format and Buffers / 配置 V4L2 采集格式与缓冲区。
    memset(&caps, 0, sizeof(caps));
    if (ioctl(fd, VIDIOC_QUERYCAP, &caps)) {
        goto OUT;
    }

    device_caps = camera_device_capabilities(caps);
    buf_type = select_capture_buffer_type(device_caps);
    if (buf_type == static_cast<v4l2_buf_type>(0))
        goto OUT;
    if (!(device_caps & V4L2_CAP_STREAMING))
        goto OUT;

    if (request.isp_roi && (!request.prefer_isp || !visiong::camera::is_isp_path(caps)))
        goto OUT;
    result = configure(caps, request);
    if (result != 0) goto OUT;
    result = -1;

    memset(&req, 0, sizeof(req));
    req.count = 4;
    if (const char* count = std::getenv("VISIONG_CAMERA_BUFFERS")) {
        if (count[0] >= '3' && count[0] <= '8' && count[1] == '\0')
            req.count = static_cast<unsigned>(count[0] - '0');
    }
    req.type = buf_type;
    req.memory = request.import_dma ? V4L2_MEMORY_DMABUF : V4L2_MEMORY_MMAP;
    if (ioctl(fd, VIDIOC_REQBUFS, &req)) {
        if (request.import_dma) result = retry_export;
        fprintf(stderr, "V4L2 Error: ioctl VIDIOC_REQBUFS failed: %s\n", strerror(errno));
        goto OUT;
    }

    // 4. AIQ Prepare / 4. 准备 AIQ。
    try {
        aiq_lease = acquire_shared_aiq_session(request.aiq.max_width, request.aiq.max_height,
                                               request.iq_file_dir, request.wdr_mode,
                                               request.sensor_policy, request.plan_width, request.plan_height, info, request.origin);
        aiq_ctx = aiq_lease ? aiq_lease->get() : nullptr;
    } catch (const std::exception& e) {
        fprintf(stderr, "V4L2 Error: %s\n", e.what());
        goto OUT;
    }

    // Apply the path-local rectangle *after* AIQ has selected the sensor mode.
    // A rejected or rounded crop must never return a stretched image.
    if (visiong::camera::is_isp_path(caps) && selection.query(fd)) {
        if (gc_window(info.sensor_mode) &&
            (selection.bounds.width != unsigned(info.sensor_width) ||
             selection.bounds.height != unsigned(info.sensor_height))) {
            VISIONG_LOG_ERROR("Camera", "GC2093 window and ISP input disagree.");
            goto OUT;
        }
        auto rect = selection.bounds;
        if (direct) {
            const auto field = request.isp_roi ? visiong::camera::roi_bounds(selection.bounds, *request.isp_roi)
                                               : selection.bounds;
            rect = visiong::camera::centered_crop(field, g.target_width, g.target_height,
                                                   g.capture_width, g.capture_height, request.automatic);
        }
        if (!selection.apply(fd, rect)) {
            result = direct ? retry_legacy : -1;
            goto OUT;
        }
        info.crop = {rect.left, rect.top, static_cast<int>(rect.width), static_cast<int>(rect.height)};
    } else if (gc_window(info.sensor_mode)) {
        goto OUT;
    } else if (direct && visiong::camera::is_isp_path(caps)) {
        result = retry_legacy;
        goto OUT;
    }
    info.crop_backend = selection.cropped() ? "isp" :
        (cap_width == static_cast<unsigned>(g.target_width) && cap_height == static_cast<unsigned>(g.target_height)
             ? "none" : "post");
    info.buffers = static_cast<int>(req.count);
    if (req.count < 2) goto OUT;

    // 5. Map Buffers.
    queue = std::make_shared<visiong::camera::QueueState>(fd, buf_type, static_cast<v4l2_memory>(req.memory));
    buffers.reserve(req.count);
    for (unsigned int i = 0; i < req.count; ++i) {
        auto slot = std::make_shared<visiong::camera::CaptureSlot>(queue, i);
        if (request.import_dma) {
            if (!allocate_camera_slot(*slot, slot_bytes)) {
                result = retry_export;
                goto OUT;
            }
            ++info.dma_imports;
        } else {
            const char* dma = std::getenv("VISIONG_CAMERA_DMA");
            if (!slot->map(fd, info.frame_bytes, !dma || std::strcmp(dma, "0") != 0)) {
                VISIONG_LOG_ERROR("Camera", "Cannot map capture slot " << i << ": " << std::strerror(errno));
                goto OUT;
            }
            if (slot->dma_fd >= 0) ++info.dma_exports;
        }
        buffers.emplace_back(std::move(slot));
    }

    return 0;

OUT:
    close();
    return result;
}

int CaptureV4L2::start_streaming() {
    bool first = false;
    if (!aiq_lease || aiq_lease->start_if_needed(first) != 0) {
        return -1;
    }

    // Another thread can have started a stream after format negotiation.
    if (!first && capture_format == RK_FMT_RGB565) return retry_565_as_yuv;
    for (const auto& slot : buffers) {
        if (!slot->enqueue()) return info.dma_imports ? retry_export : -1;
    }

    if (ioctl(fd, VIDIOC_STREAMON, &buf_type) < 0) {
        fprintf(stderr, "V4L2 Error: ioctl VIDIOC_STREAMON failed: %s\n", strerror(errno));
        return info.dma_imports ? retry_export : -1;
    }

    streaming = true;
    if (!selection.verify(fd)) return retry_legacy;
    {
        auto& state = g_shared_aiq;
        std::lock_guard<std::mutex> lock(state.mutex);
        info.hdr = state.wdr_mode != RK_AIQ_WORKING_MODE_NORMAL;
        IspOrientation now{};
        if (state.outputs.empty())
            state.use_isp_flip = state.gc2093 && ioctl(fd, get_mf, &now) == 0;
        orientation_epoch = state.orientation_epoch.load();
        if (state.use_isp_flip) {
            if (!write_orientation(fd, state.orientation)) return -1;
            if (now.flip || now.mirror || state.orientation.flip || state.orientation.mirror)
                --orientation_epoch; // Drain any frames produced before the update.
        }
        state.outputs.push_back(fd);
    }
    if (capture_format != RK_FMT_RGB565) {
        // The first format query can predate AIQ programming the ISP range.
        v4l2_format active{};
        active.type = buf_type;
        unsigned range = V4L2_QUANTIZATION_DEFAULT;
        if (ioctl(fd, VIDIOC_G_FMT, &active) == 0)
            range = buf_type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE ?
                active.fmt.pix_mp.quantization : active.fmt.pix.quantization;
        info.yuv_range = range == V4L2_QUANTIZATION_FULL_RANGE ? "full" :
                         range == V4L2_QUANTIZATION_LIM_RANGE ? "limited" : "unknown";
        const char* override_range = std::getenv("VISIONG_CAMERA_RANGE");
        if (override_range && (!std::strcmp(override_range, "full") ||
                               !std::strcmp(override_range, "limited")))
            info.yuv_range = override_range;
    }
    if (first && gc_window(info.sensor_mode)) {
        // An accepted format and an advertised interval are not proof of a
        // functioning high-rate MIPI link. Never change FPS when adding a sub.
        try {
            ISPController(aiq_ctx, info.sensor_max_fps).set_frame_rate(info.sensor_max_fps);
            // The GC2093 window registers can latch only after streaming begins.
            for (int i = 0; i < 8; ++i) if (read_frame(nullptr)) return -1;
            std::lock_guard<std::mutex> guard(g_shared_aiq.mutex);
            const auto& p = g_shared_aiq.profile;
            if (!p.window || !g_shared_aiq.sensor) return -1;
            g_shared_aiq.sensor->position(*p.window, p.origin[0], p.origin[1], false);
        } catch (const std::exception& e) {
            VISIONG_LOG_WARN("Camera", "Window verification failed: " << e.what());
            return -1;
        }
        const uint64_t start = info.timestamp_us;
        const uint32_t sequence = info.sequence;
        const auto damaged = info.damaged;
        for (int i = 0; i < 12; ++i) if (read_frame(nullptr)) return -1;
        if (uint32_t(info.sequence) - sequence != 12 || info.damaged != damaged ||
            queue->requeue_errors.load() || !visiong::camera::gc2093_cadence(start, info.timestamp_us, 12, info.sensor_max_fps)) {
            VISIONG_LOG_WARN("Camera", "Window cadence or continuity check failed.");
            return -1;
        }
    }
    return 0;
}

// On success the external MB owns this lease, including asynchronous users.
// On failure the capture thread keeps it until the CPU fallback copy is done.
static RK_S32 v4l2_mb_free_cb(void* opaque) {
    delete static_cast<visiong::camera::FrameLease*>(opaque);
    return 0;
}

int CaptureV4L2::read_frame(ImageBuffer* out, bool latest) {
    const uint64_t epoch = g_shared_aiq.orientation_epoch.load();
    if (orientation_epoch != epoch) {
        // Other outputs (including open_stream) discard their own old buffers.
        orientation_epoch = epoch;
        for (int i = 0; i < 4; ++i)
            if (read_raw(nullptr, true)) return -1;
    }
    return read_raw(out, latest);
}

int CaptureV4L2::read_raw(ImageBuffer* out, bool latest) {
    using namespace visiong::camera;
    const size_t bytes = visiong::is_gray8_format(capture_format)
                             ? static_cast<size_t>(info.stride) * cap_height
                             : static_cast<size_t>(info.frame_bytes);
    FrameLease current;
    size_t offset = 0;
    // A bounded drain prevents starvation even with an unusually fast producer.
    for (size_t n = 0; n < buffers.size(); ++n) {
        QueueBuffer buf(buf_type, 0, queue->memory);
        const int result = dequeue(fd, buf, !current.slot);
        if (result == 1) break;
        if (result < 0) {
            if (current.slot) break;
            VISIONG_LOG_WARN("Camera", "DQBUF: " << std::strerror(errno));
            return -1;
        }
        if (buf.value.index >= buffers.size()) return -1;
        FrameLease next;
        next.slot = buffers[buf.value.index];
        const bool multi = buf_type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        const size_t start = multi ? buf.plane.data_offset : 0;
        const size_t used = multi ? buf.plane.bytesused : buf.value.bytesused;
        if ((buf.value.flags & V4L2_BUF_FLAG_ERROR) ||
            start > next.slot->length || bytes > next.slot->length - start ||
            (used && (used > next.slot->length || start + bytes > used))) {
            ++info.damaged;
            continue;
        }
        if (current.slot) ++info.skipped;
        current.slot.swap(next.slot);
        offset = start;
        info.sequence = buf.value.sequence;
        info.timestamp_us = uint64_t(buf.value.timestamp.tv_sec) * 1000000ULL + buf.value.timestamp.tv_usec;
        cadence.record(buf.value.sequence, info.timestamp_us);
        if (!latest) break;
    }
    if (!current.slot) return -1;
    if (!out) { ++info.skipped; return 0; }

    auto* data = static_cast<RK_U8*>(current.slot->data) + offset;
    // A consumer may keep an arbitrary list of snapshots. Preserve at
    // least one capture slot instead of stalling on the next DQBUF. Slots
    // are retained only by this vector and by an active frame lease.
    const bool saturated = std::all_of(buffers.begin(), buffers.end(),
                                       [](const auto& slot) { return slot.use_count() > 1; });
    if (saturated && current.slot->dma_fd >= 0) ++info.pressure_copies;
    if (!saturated && current.slot->dma_fd >= 0 && offset == 0) {
        if (current.slot->imported) {
            // Retain the queue lease, not merely the MMZ handle. The last consumer
            // returns the slot to V4L2, or frees it if the stream already closed.
            auto owner = std::make_shared<FrameLease>(std::move(current));
            ImageBuffer image(cap_width, cap_height, capture_format, data, bytes, {});
            image.m_mb_blk = owner->slot->imported.get();
            image.m_dma_fd = owner->slot->dma_fd;
            image.m_mb_blk_handle_sptr = std::move(owner);
            image.w_stride = info.stride;
            visiong::bufstate::mark_device_write(image, visiong::bufstate::BufferOwner::Camera);
            *out = std::move(image);
            return 0;
        }
        MB_EXT_CONFIG_S ext{};
        ext.pu8VirAddr = data;
        ext.s32Fd = current.slot->dma_fd;
        ext.u64Size = bytes;
        ext.pFreeCB = v4l2_mb_free_cb;
        auto owner = std::make_unique<FrameLease>(std::move(current));
        ext.pOpaque = owner.get();
        MB_BLK mb = MB_INVALID_HANDLE;
        if (RK_MPI_SYS_CreateMB(&mb, &ext) == RK_SUCCESS && mb != MB_INVALID_HANDLE) {
            owner.release();
            *out = ImageBuffer(cap_width, cap_height, capture_format, mb);
            out->w_stride = info.stride;
            out->h_stride = cap_height;
            visiong::bufstate::mark_device_write(*out, visiong::bufstate::BufferOwner::Camera);
            return 0;
        }
        current.slot = std::move(owner->slot);
    }

    // CPU fallback for drivers without DMA-BUF or an unsupported payload offset.
    auto& copy = fallback_cpu_frames[fallback_cpu_index];
    fallback_cpu_index = (fallback_cpu_index + 1) % fallback_cpu_frames.size();
    if (!copy || !copy.unique()) copy = std::make_shared<std::vector<unsigned char>>();
    copy->resize(bytes);
    if (current.slot->dma_fd >= 0) {
        const auto view = visiong::bufstate::make_dma_view(
            current.slot->dma_fd, current.slot->data, current.slot->length);
        visiong::bufstate::mark_device_write(view, visiong::bufstate::BufferOwner::Camera);
        visiong::bufstate::prepare_cpu_read(view);
    }
    std::memcpy(copy->data(), data, bytes);
    *out = ImageBuffer(cap_width, cap_height, capture_format, copy->data(), bytes, copy);
    out->w_stride = info.stride;
    ++info.cpu_copies;
    return 0;
}

CameraCaptureInfo CaptureV4L2::stats() const {
    auto snapshot = info;
    auto& state = g_shared_aiq;
    std::lock_guard<std::mutex> lock(state.mutex);
    snapshot.flip_backend = state.use_isp_flip ? "isp" : "aiq";
    snapshot.flip = state.orientation.flip;
    snapshot.mirror = state.orientation.mirror;
    snapshot.dequeued = cadence.dequeued();
    snapshot.sequence_gaps = cadence.gaps();
    snapshot.capture_fps = cadence.fps();
    if (queue) snapshot.requeue_errors = queue->requeue_errors.load();
    return snapshot;
}

void CaptureV4L2::set_orientation(ISPController& aiq, bool flip, bool mirror) {
    auto& state = g_shared_aiq;
    std::lock_guard<std::mutex> lock(state.mutex);
    const IspOrientation next{uint8_t(mirror), uint8_t(flip)};
    if (state.use_isp_flip) {
        if (state.orientation.flip == flip && state.orientation.mirror == mirror) return;
        for (int output : state.outputs) {
            if (!write_orientation(output, next)) {
                for (int restore : state.outputs) write_orientation(restore, state.orientation);
                ++state.orientation_epoch;
                throw std::runtime_error("Camera: ISP rejected a flip or mirror update.");
            }
        }
        ++state.orientation_epoch;
    } else {
        aiq.set_flip(flip, mirror);
    }
    state.orientation = next;
}

int CaptureV4L2::stop_streaming() {
    if (fd >= 0 && streaming) {
        {
            auto& state = g_shared_aiq;
            std::lock_guard<std::mutex> lock(state.mutex);
            auto it = std::find(state.outputs.begin(), state.outputs.end(), fd);
            if (it != state.outputs.end()) {
                state.outputs.erase(it);
                if (state.use_isp_flip && (state.orientation.flip || state.orientation.mirror))
                    write_orientation(fd, {uint8_t(state.outputs.empty() ? 0 : state.orientation.mirror), 0});
            }
        }
        ioctl(fd, VIDIOC_STREAMOFF, &buf_type);
        streaming = false;
    }
    return 0;
}

int CaptureV4L2::close() {
    if (queue) queue->detach();
    stop_streaming();
    buffers.clear();
    queue.reset();
    if (fd >= 0) {
        if (!selection.reset(fd)) VISIONG_LOG_WARN("Camera", "Could not restore ISP crop bounds.");
        ::close(fd);
        fd = -1;
    }
    aiq_ctx = nullptr;
    aiq_lease.reset();
    return 0;
}


namespace {
struct CapturePool {
    MB_POOL handle = MB_INVALID_POOLID;
    ~CapturePool() {
        if (handle != MB_INVALID_POOLID) RK_MPI_MB_DestroyPool(handle);
    }
    static std::shared_ptr<CapturePool> create(size_t bytes, unsigned count) {
        auto pool = std::make_shared<CapturePool>();
        MB_POOL_CONFIG_S cfg{};
        cfg.u64MBSize = bytes;
        cfg.u32MBCnt = count;
        cfg.enAllocType = MB_ALLOC_TYPE_DMA;
        cfg.bPreAlloc = RK_TRUE;
        pool->handle = RK_MPI_MB_CreatePool(&cfg);
        return pool->handle == MB_INVALID_POOLID ? nullptr : pool;
    }
};
}  // namespace

struct CameraImpl {
    mutable std::recursive_mutex mutex;
    std::unique_ptr<CaptureV4L2> v4l2_capture;
    std::unique_ptr<Camera> sub_camera;
    int target_width = 0;
    int target_height = 0;
    int actual_capture_width = 0;
    int actual_capture_height = 0;
    std::array<int,2> origin{};
    int sensor_max_width = 0;
    int sensor_max_height = 0;
    PIXEL_FORMAT_E output_format = RK_FMT_YUV420SP;
    std::string format_label = "yuv";
    CameraCropMode crop_mode;
    std::string requested_crop_mode = "auto";
    std::string isp_path_label = "main";
    std::string device_path = "/dev/video11";
    bool hdr_enabled = false;
    std::atomic<bool> initialized{false};
    const char* iq_files_dir = "/etc/iqfiles/";
    std::unique_ptr<ISPController> isp_controller;
    std::shared_ptr<CapturePool> convert_pool;
    std::shared_ptr<CapturePool> crop_pool;
    int crop_vir_width = 0;
    int crop_vir_height = 0;
    size_t crop_mb_size = 0;
};
Camera::Camera(int target_width,
               int target_height,
               const std::string& format,
               bool hdr_enabled,
               const std::string& crop_mode,
               const std::string& isp_path)
    : Camera(target_width, target_height, format, hdr_enabled, crop_mode, isp_path, "auto") {}

Camera::Camera(int target_width, int target_height, const std::string& format, bool hdr_enabled,
               const std::string& crop_mode, const std::string& isp_path, const std::string& sensor_mode,
               CameraIspRoi isp_roi, CameraSubSize sub_size)
    : Camera(target_width, target_height, format, hdr_enabled, crop_mode, isp_path,
             sensor_mode, isp_roi, sub_size, std::nullopt) {}

Camera::Camera(int target_width, int target_height, const std::string& format, bool hdr_enabled,
               const std::string& crop_mode, const std::string& isp_path, const std::string& sensor_mode,
               CameraIspRoi isp_roi, CameraSubSize sub_size, CameraSensorOrigin sensor_origin)
    : Camera() {
    if (!init(target_width, target_height, format, hdr_enabled, crop_mode, isp_path, sensor_mode, isp_roi, sub_size, sensor_origin)) {
        VISIONG_LOG_ERROR("Camera", "Initialization failed in constructor.");
        if (isp_roi)
            throw std::runtime_error("Camera: ISP could not deliver the requested region.");
        if (sensor_origin || gc_window(sensor_mode) || sub_size)
            throw std::runtime_error("Camera: requested sensor configuration could not be started.");
    }
}

Camera::Camera()
    : m_impl(std::make_unique<CameraImpl>()) {
    visiong::initialize_camera_log_filter();
}

Camera::~Camera() {
    release();
}

bool Camera::init(int user_width,
                  int user_height,
                  const std::string& format,
                  bool hdr_enabled,
                  const std::string& crop_mode,
                  const std::string& isp_path) {
    return init(user_width, user_height, format, hdr_enabled, crop_mode, isp_path, "auto");
}

bool Camera::init(int user_width, int user_height, const std::string& format, bool hdr_enabled,
                  const std::string& crop_mode, const std::string& isp_path, const std::string& sensor_mode,
                  CameraIspRoi isp_roi, CameraSubSize sub_size) {
    return init(user_width, user_height, format, hdr_enabled, crop_mode, isp_path, sensor_mode,
                isp_roi, sub_size, std::nullopt);
}

bool Camera::init(int user_width, int user_height, const std::string& format, bool hdr_enabled,
                  const std::string& crop_mode, const std::string& isp_path, const std::string& sensor_mode,
                  CameraIspRoi isp_roi, CameraSubSize sub_size, CameraSensorOrigin sensor_origin) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    if (sensor_origin) {
        const auto [x,y] = *sensor_origin;
        const auto* w = gc_window(sensor_mode);
        if (hdr_enabled || (!w && sensor_mode != "window") || x < 0 || y < 0 ||
            x > 1280 || y > 600 || ((x|y)&1) || (w && !visiong::camera::valid_gc_origin(*w,x,y)))
            throw std::invalid_argument("sensor_origin requires a linear window and an even, in-bounds (x,y)");
        if (m_impl->initialized)
            throw std::runtime_error("Release the active camera before changing sensor_origin");
    }
    if (sensor_mode != "full" && sensor_mode != "auto" && sensor_mode != "window" && !gc_window(sensor_mode))
        throw std::invalid_argument("sensor_mode must be auto, full, window, 720p90, 540p120, 480p126, or 640x640p105.");
    if (hdr_enabled && gc_window(sensor_mode))
        throw std::invalid_argument("GC2093 high-rate windows are linear only. Use auto or full for HDR.");
    if (sub_size && ((*sub_size)[0] <= 0 || (*sub_size)[1] <= 0 ||
                     (*sub_size)[0] > 65535 || (*sub_size)[1] > 65535))
        throw std::invalid_argument("sub_size must contain valid positive dimensions.");
    if (isp_roi && !visiong::camera::valid_roi(*isp_roi, user_width, user_height))
        throw std::invalid_argument("isp_roi requires an even (x, y, width, height) covering the output.");
    if (isp_roi && m_impl->initialized)
        throw std::runtime_error("Release the current stream before selecting a new ISP region.");
    if (m_impl->initialized)
        return true;
    if (user_width <= 0 || user_height <= 0) {
        VISIONG_LOG_ERROR("Camera", "Invalid user dimensions provided to init().");
        return false;
    }

    m_impl->hdr_enabled = hdr_enabled;
    m_impl->requested_crop_mode = trim_copy(crop_mode.empty() ? std::string("auto") : crop_mode);
    const CameraCropMode requested_crop_mode = parse_camera_crop_mode(m_impl->requested_crop_mode);

    if (!visiong_init_sys_if_needed()) return false;
    // On a switchable kernel the AIQ graph must be prepared before asking ISP
    // paths for their limits. Keep the lease until the real output is open.
    std::shared_ptr<SharedAiqLease> bootstrap;
    // Pin absolute coordinates to the full field unless a window was explicitly
    // selected. A secondary stream always inherits the actual parent mode.
    const bool fixed_field = isp_roi || requested_crop_mode.strategy == CameraCropMode::Strategy::FixedAspect;
    // "auto" preserves the field of view across output resolutions. It must
    // also refuse to join an unrelated session already using a sensor window.
    // sub() and open_stream() pass the parent sensor mode explicitly.
    std::string policy_mode = (sensor_mode == "auto" || (sensor_mode == "window" && fixed_field && !sensor_origin))
                                  ? "full" : sensor_mode;
    const int plan_w = std::max(user_width, sub_size ? (*sub_size)[0] : 0);
    const int plan_h = std::max(user_height, sub_size ? (*sub_size)[1] : 0);
    const auto wdr = hdr_enabled ? RK_AIQ_WORKING_MODE_ISP_HDR2 : RK_AIQ_WORKING_MODE_NORMAL;
    for (;;) {
        CameraCaptureInfo initial;
        try {
            bootstrap = acquire_shared_aiq_session(1920, 1080, m_impl->iq_files_dir, wdr, policy_mode,
                                                   plan_w, plan_h, initial, sensor_origin, true);
            break;
        } catch (const std::exception& e) {
            if (sensor_origin || policy_mode != "window" || !gc_window(initial.sensor_mode)) {
                VISIONG_LOG_ERROR("Camera", "Sensor negotiation failed: " << e.what());
                return false;
            }
            VISIONG_LOG_WARN("Camera", "Window negotiation failed, retrying the full sensor.");
            policy_mode = "full";
        }
    }
    const std::string selected_isp_path = choose_camera_isp_path(user_width,
                                                                 user_height,
                                                                 m_impl->requested_crop_mode,
                                                                 isp_path);
    const CameraIspPath resolved_isp_path = resolve_camera_isp_path(selected_isp_path);
    m_impl->isp_path_label = resolved_isp_path.label;
    m_impl->device_path = resolved_isp_path.device_path;

    const CameraResolutionCaps sensor_caps = probe_camera_resolution_caps(m_impl->device_path.c_str());
    m_impl->sensor_max_width = sensor_caps.max_width;
    m_impl->sensor_max_height = sensor_caps.max_height;
    m_impl->crop_mode = resolve_camera_crop_mode(requested_crop_mode, sensor_caps);
    CameraResolutionCaps aiq_caps = probe_camera_system_resolution_caps();
    if (!aiq_caps.is_valid()) {
        aiq_caps = sensor_caps;
    }

    const std::string effective_format = normalize_camera_format_token(format);
    if (effective_format != format) {
        VISIONG_LOG_INFO("Camera", "Normalizing format token '" << format << "' -> '" << effective_format << "'.");
    }

    try {
        m_impl->output_format = visiong::parse_camera_pixel_format(effective_format);
        m_impl->format_label = effective_format;
    } catch (const std::exception& e) {
        VISIONG_LOG_ERROR("Camera", "Invalid format: " << e.what());
        throw;
    }

    const CameraGeometryPlan geometry_plan =
        build_camera_geometry_plan(user_width, user_height, m_impl->crop_mode, sensor_caps);

    m_impl->target_width = geometry_plan.target_width;
    m_impl->target_height = geometry_plan.target_height;
    m_impl->actual_capture_width = geometry_plan.capture_width;
    m_impl->actual_capture_height = geometry_plan.capture_height;

    if (sensor_caps.is_valid()) {
        VISIONG_LOG_INFO("Camera",
                         "Detected camera max capture size via " << sensor_caps.source << ": "
                                                                 << sensor_caps.max_width << "x"
                                                                 << sensor_caps.max_height << " ("
                                                                 << sensor_caps.ratio_label << ")");
    } else {
        VISIONG_LOG_WARN("Camera",
                         "Failed to probe the camera max capture size via V4L2. Auto crop falls back to 16:9.");
    }

    VISIONG_LOG_INFO("Camera",
                     "User request " << user_width << "x" << user_height << ", format " << format
                                     << " (effective " << effective_format << "), requested crop_mode "
                                     << m_impl->requested_crop_mode << ", effective crop_mode "
                                     << m_impl->crop_mode.label << ", isp_path "
                                     << m_impl->isp_path_label << " (" << m_impl->device_path << ")");
    VISIONG_LOG_INFO("Camera",
                     "Final target (aligned): " << m_impl->target_width << "x" << m_impl->target_height);

    try {
        CaptureRequest request{geometry_plan, aiq_caps,
                               requested_crop_mode.strategy == CameraCropMode::Strategy::Auto,
                               m_impl->output_format, true,
                               m_impl->iq_files_dir,
                               wdr, policy_mode, isp_roi, plan_w, plan_h, sensor_origin};
        const char* policy = std::getenv("VISIONG_ISP_CROP");
        const bool required = isp_roi || (policy && std::strcmp(policy, "required") == 0);
        request.prefer_isp = !policy || std::strcmp(policy, "0") != 0;
        const char* dma = std::getenv("VISIONG_CAMERA_DMA");
        const bool require_import = dma && std::strcmp(dma, "import") == 0;
        request.import_dma = require_import || !dma || std::strcmp(dma, "auto") == 0;

        for (;;) {
            auto capture = std::make_unique<CaptureV4L2>();
            int ret = capture->open_and_prepare(m_impl->device_path, request);
            bootstrap.reset();
            if (!ret) ret = capture->start_streaming();
            if (!ret) {
                if (required && capture->info.crop_backend == "post")
                    throw std::runtime_error("ISP crop required but not supported on this path.");
                m_impl->v4l2_capture = std::move(capture);
                break;
            }
            if (ret == CaptureV4L2::retry_565_as_yuv && request.native_565) {
                request.native_565 = false;
                continue;
            }
            if (ret == CaptureV4L2::retry_export && request.import_dma && !require_import) {
                VISIONG_LOG_WARN("Camera", "DMA import unavailable, retrying with V4L2-owned buffers.");
                request.import_dma = false;
                continue;
            }
            if (!sensor_origin && request.sensor_policy == "window" && gc_window(capture->info.sensor_mode)) {
                // Reprobe path limits and rebuild the crop geometry in the full field.
                // The explicit policy prevents another fallback.
                capture.reset();
                return init(user_width, user_height, format, hdr_enabled, crop_mode, isp_path,
                            "full", isp_roi, sub_size);
            }
            if (ret != CaptureV4L2::retry_legacy || required || !request.prefer_isp)
                throw std::runtime_error("Failed to negotiate or start V4L2 capture.");
            VISIONG_LOG_WARN("Camera", "Direct ISP negotiation rejected. Retrying with post-capture geometry.");
            request.prefer_isp = false;
        }
        const auto& info = m_impl->v4l2_capture->info;
        m_impl->isp_controller = std::make_unique<ISPController>(
            m_impl->v4l2_capture->get_aiq_context(), info.sensor_max_fps);
        VISIONG_LOG_INFO("Camera", "Capture " << info.capture_format << " stride=" << info.stride
                         << " crop=" << info.crop_backend << " (" << info.crop[0] << "," << info.crop[1]
                         << " " << info.crop[2] << "x" << info.crop[3] << ")");
    } catch (const std::exception& e) {
        VISIONG_LOG_ERROR("Camera", "Error during V4L2 initialization: " << e.what());
        if (m_impl->v4l2_capture) {
            m_impl->v4l2_capture->close();
            m_impl->v4l2_capture.reset();
        }
        m_impl->isp_controller.reset();
        return false;
    }
    {
        std::lock_guard<std::mutex> guard(g_shared_aiq.mutex);
        m_impl->origin = g_shared_aiq.profile.origin;
    }
    m_impl->initialized = true;
    m_impl->actual_capture_width = m_impl->v4l2_capture->get_width();
    m_impl->actual_capture_height = m_impl->v4l2_capture->get_height();

    // Pre-allocate crop buffers only when the selected mode really needs center crop.
    // 仅在当前模式确实需要居中裁切时预分配裁切缓冲。
    if (should_center_crop(m_impl->crop_mode,
                           m_impl->actual_capture_width,
                           m_impl->actual_capture_height,
                           m_impl->target_width,
                           m_impl->target_height)) {
        m_impl->crop_vir_width = (m_impl->target_width + 15) & ~15;
        m_impl->crop_vir_height = (m_impl->target_height + 1) & ~1;
        m_impl->crop_mb_size = static_cast<size_t>(m_impl->crop_vir_width) * m_impl->crop_vir_height * 3 / 2;

        m_impl->crop_pool = CapturePool::create(m_impl->crop_mb_size, 3);
        if (!m_impl->crop_pool) {
            VISIONG_LOG_WARN("Camera",
                             "Failed to create crop pool; crop path will use fallback allocations.");
            m_impl->crop_vir_width = 0;
            m_impl->crop_vir_height = 0;
            m_impl->crop_mb_size = 0;
        } else {
            VISIONG_LOG_INFO("Camera",
                             "Crop pool ready: " << m_impl->crop_vir_width << "x" << m_impl->crop_vir_height
                                                 << " mb_size=" << m_impl->crop_mb_size);
        }
    } else {
        m_impl->crop_vir_width = 0;
        m_impl->crop_vir_height = 0;
        m_impl->crop_mb_size = 0;
    }

    // Zero-copy YUV->RGB/BGR: RGA writes directly into pooled DMA buffers. / 零拷贝 YUV->RGB/BGR：由 RGA 直接写入池化 DMA 缓冲区。
    if (m_impl->output_format == RK_FMT_RGB888 || m_impl->output_format == RK_FMT_BGR888) {
        const size_t stride = align_up(m_impl->target_width, 16);
        m_impl->convert_pool = CapturePool::create(stride * m_impl->target_height * 3, 2);
        if (!m_impl->convert_pool) {
            VISIONG_LOG_WARN("Camera",
                             "Failed to create convert pool for zero-copy RGB; will fall back to copy path.");
        }
    }

    VISIONG_LOG_INFO("Camera",
                     "Initialized via V4L2. Actual capture size: " << m_impl->actual_capture_width << "x"
                                                                     << m_impl->actual_capture_height);
    return true;
}

ImageBuffer Camera::snapshot() { return snapshot_impl(false); }
ImageBuffer Camera::snapshot_latest() { return snapshot_impl(true); }

ImageBuffer Camera::snapshot_impl(bool latest) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    if (!m_impl->initialized || !m_impl->v4l2_capture) {
        return ImageBuffer();
    }

    ImageBuffer raw_yuv_frame;
    if (m_impl->v4l2_capture->read_frame(&raw_yuv_frame, latest) != 0) {
        VISIONG_LOG_WARN("Camera", "Failed to read frame from V4L2 device.");
        return ImageBuffer();
    }

    return finish_snapshot(std::move(raw_yuv_frame));
}

// Defer crop fallback and color conversion until after queue selection or
// dual-path synchronization. Discarded frames never need these operations.
ImageBuffer Camera::finish_snapshot(ImageBuffer raw_yuv_frame) {
    const bool full_yuv = visiong::is_yuv420sp_format(raw_yuv_frame.format) &&
                          m_impl->v4l2_capture->info.yuv_range == "full";
    if (full_yuv) raw_yuv_frame.set_yuv_full_range(true);
    ImageBuffer cropped_yuv_frame;
    const ImageBuffer* processing_buf = &raw_yuv_frame;

    if (m_impl->target_width != m_impl->actual_capture_width || m_impl->target_height != m_impl->actual_capture_height) {
        const bool can_center_crop = should_center_crop(m_impl->crop_mode,
                                                        m_impl->actual_capture_width,
                                                        m_impl->actual_capture_height,
                                                        m_impl->target_width,
                                                        m_impl->target_height);
        int crop_x = (m_impl->actual_capture_width - m_impl->target_width) / 2;
        int crop_y = (m_impl->actual_capture_height - m_impl->target_height) / 2;
        crop_x = (crop_x / 2) * 2;
        crop_y = (crop_y / 2) * 2;

        bool geometry_fixed = false;
        if (can_center_crop && raw_yuv_frame.is_zero_copy() && raw_yuv_frame.get_dma_fd() >= 0 &&
            m_impl->crop_pool && m_impl->crop_vir_width > 0 && m_impl->crop_vir_height > 0 &&
            m_impl->crop_mb_size > 0) {
            MB_BLK crop_mb = RK_MPI_MB_GetMB(m_impl->crop_pool->handle, static_cast<RK_U64>(m_impl->crop_mb_size), RK_FALSE);
            if (crop_mb != MB_INVALID_HANDLE) {
                void* crop_vir_addr = RK_MPI_MB_Handle2VirAddr(crop_mb);
                const int crop_fd = RK_MPI_MB_Handle2Fd(crop_mb);
                const size_t crop_mb_size = RK_MPI_MB_GetSize(crop_mb);
                if (crop_vir_addr && crop_fd >= 0 && crop_mb_size >= m_impl->crop_mb_size) {
                    try {
                        RgaDmaBuffer src_dma(raw_yuv_frame.get_dma_fd(),
                                             const_cast<void*>(raw_yuv_frame.get_data()),
                                             raw_yuv_frame.get_size(),
                                             raw_yuv_frame.width,
                                             raw_yuv_frame.height,
                                             static_cast<int>(raw_yuv_frame.format),
                                             raw_yuv_frame.w_stride,
                                             raw_yuv_frame.h_stride);
                        RgaDmaBuffer dst_dma(crop_fd,
                                             crop_vir_addr,
                                             crop_mb_size,
                                             m_impl->target_width,
                                             m_impl->target_height,
                                             static_cast<int>(raw_yuv_frame.format),
                                             m_impl->crop_vir_width,
                                             m_impl->crop_vir_height);
                        im_rect crop_rect = {crop_x, crop_y, m_impl->target_width, m_impl->target_height};
                        visiong::bufstate::prepare_device_read(src_dma, visiong::bufstate::BufferOwner::RGA);
                        visiong::bufstate::prepare_device_write(dst_dma,
                                                               visiong::bufstate::BufferOwner::RGA,
                                                               visiong::bufstate::AccessIntent::Overwrite);
                        if (imcrop(src_dma.get_buffer(), dst_dma.get_buffer(), crop_rect) == IM_STATUS_SUCCESS) {
                            cropped_yuv_frame =
                                ImageBuffer(m_impl->target_width, m_impl->target_height, raw_yuv_frame.format, crop_mb, m_impl->crop_pool);
                            if (full_yuv) cropped_yuv_frame.set_yuv_full_range(true);
                            cropped_yuv_frame.w_stride = m_impl->crop_vir_width;
                            cropped_yuv_frame.h_stride = m_impl->crop_vir_height;
                            visiong::bufstate::mark_device_write(cropped_yuv_frame,
                                                                 visiong::bufstate::BufferOwner::RGA);
                            processing_buf = &cropped_yuv_frame;
                            geometry_fixed = true;
                        } else {
                            RK_MPI_MB_ReleaseMB(crop_mb);
                        }
                    } catch (...) {
                        RK_MPI_MB_ReleaseMB(crop_mb);
                    }
                } else {
                    RK_MPI_MB_ReleaseMB(crop_mb);
                }
            }
        }

        if (!geometry_fixed && can_center_crop) {
            try {
                cropped_yuv_frame =
                    raw_yuv_frame.crop(std::make_tuple(crop_x, crop_y, m_impl->target_width, m_impl->target_height));
                processing_buf = &cropped_yuv_frame;
                geometry_fixed = true;
            } catch (const std::exception& e) {
                VISIONG_LOG_WARN("Camera", "Center crop failed, will retry with resize fallback: " << e.what());
            }
        }

        if (!geometry_fixed) {
            try {
                // Fall back to resize when cropping is disabled or the driver returned an odd geometry.
                // 关闭裁切或驱动返回意外尺寸时，退回到缩放以保证输出尺寸稳定。
                cropped_yuv_frame = raw_yuv_frame.resize(m_impl->target_width, m_impl->target_height);
                processing_buf = &cropped_yuv_frame;
            } catch (const std::exception& e) {
                VISIONG_LOG_ERROR("Camera", "Failed to normalize snapshot geometry: " << e.what());
            }
        }
    }

    // If output already matches requested YUV format, return without extra copy. / 如果输出已经符合请求的 YUV 格式，则直接返回而不再额外拷贝。
    if (processing_buf->format == m_impl->output_format) {
        if (processing_buf == &raw_yuv_frame)
            return std::move(raw_yuv_frame);
        if (processing_buf == &cropped_yuv_frame)
            return std::move(cropped_yuv_frame);
        return processing_buf->copy();
    }

    // Zero-copy path: source is DMA YUV, destination is RGB/BGR with convert pool. / 零拷贝路径：源为 DMA YUV，目标为使用 convert 池的 RGB/BGR。
    const bool want_rgb_bgr = (m_impl->output_format == RK_FMT_RGB888 || m_impl->output_format == RK_FMT_BGR888);
    const bool src_is_yuv =
        (processing_buf->format == RK_FMT_YUV420SP || processing_buf->format == RK_FMT_YUV420SP_VU);
    if (want_rgb_bgr && src_is_yuv && processing_buf->is_zero_copy() && processing_buf->get_dma_fd() >= 0 &&
        m_impl->convert_pool) {
        const int w = processing_buf->width;
        const int h = processing_buf->height;
        const int w_stride = align_up(w, 16);
        const size_t rgb_size = static_cast<size_t>(w_stride) * h * 3;
        MB_BLK mb_blk = RK_MPI_MB_GetMB(m_impl->convert_pool->handle, static_cast<RK_U64>(rgb_size), RK_FALSE);
        if (mb_blk != MB_INVALID_HANDLE) {
            void* dst_vir = RK_MPI_MB_Handle2VirAddr(mb_blk);
            const int fd = RK_MPI_MB_Handle2Fd(mb_blk);
            const size_t mb_size = RK_MPI_MB_GetSize(mb_blk);
            RgaDmaBuffer src_dma(processing_buf->get_dma_fd(), const_cast<void*>(processing_buf->get_data()),
                                 processing_buf->get_size(), w, h, static_cast<int>(processing_buf->format),
                                 processing_buf->w_stride, processing_buf->h_stride);
            RgaDmaBuffer dst_dma(fd, dst_vir, mb_size, w, h, static_cast<int>(m_impl->output_format), w_stride, h);
            int src_rga = convert_mpi_to_rga_format(static_cast<int>(processing_buf->format));
            int dst_rga = convert_mpi_to_rga_format(static_cast<int>(m_impl->output_format));
            visiong::bufstate::prepare_device_read(src_dma, visiong::bufstate::BufferOwner::RGA);
            visiong::bufstate::prepare_device_write(dst_dma,
                                                   visiong::bufstate::BufferOwner::RGA,
                                                   visiong::bufstate::AccessIntent::Overwrite);
            if (imcvtcolor(src_dma.get_buffer(), dst_dma.get_buffer(), src_rga, dst_rga,
                           full_yuv ? IM_YUV_TO_RGB_BT601_FULL : IM_COLOR_SPACE_DEFAULT) ==
                IM_STATUS_SUCCESS) {
                ImageBuffer converted(w, h, m_impl->output_format, mb_blk, m_impl->convert_pool);
                converted.w_stride = w_stride;
                visiong::bufstate::mark_device_write(converted, visiong::bufstate::BufferOwner::RGA);
                return converted;
            }
            RK_MPI_MB_ReleaseMB(mb_blk);
        }
    }

    try {
        return processing_buf->to_format(m_impl->output_format);
    } catch (const std::exception& e) {
        VISIONG_LOG_ERROR("Camera", "Failed to convert frame to target format: " << e.what());
        return processing_buf->copy();
    }
}

static void validate_secondary(const CameraCaptureInfo& parent, int target_width, int target_height) {
    if (target_width <= 0 || target_height <= 0) {
        throw std::invalid_argument("open_stream: target_width and target_height must be positive.");
    }

    if (gc_window(parent.sensor_mode) &&
        (target_width > parent.sensor_width || target_height > parent.sensor_height))
        throw std::invalid_argument("Secondary exceeds the active sensor window. Pass sub_size=(w,h) "
                                    "when opening the parent or use sensor_mode='full'.");
}

std::unique_ptr<Camera> Camera::open_stream(int target_width,
                                            int target_height,
                                            const std::string& format,
                                            const std::string& crop_mode,
                                            const std::string& isp_path,
                                            CameraIspRoi isp_roi) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    if (!m_impl->initialized.load()) {
        throw std::runtime_error("open_stream: Camera is not initialized. Please call init() first.");
    }
    validate_secondary(m_impl->v4l2_capture->info, target_width, target_height);
    const std::string requested_format = visiong::to_lower_copy(trim_copy(format));
    const std::string stream_format =
        requested_format.empty() || requested_format == "auto" ? m_impl->format_label : requested_format;
    const std::string stream_crop_mode = trim_copy(crop_mode.empty() ? std::string("auto") : crop_mode);
    const std::string requested_isp_path = trim_copy(isp_path);
    const std::string requested_isp_key = visiong::to_lower_copy(requested_isp_path);
    const std::string stream_isp_path =
        requested_isp_key.empty() || requested_isp_key == "auto"
            ? choose_camera_isp_path(target_width,
                                     target_height,
                                     stream_crop_mode,
                                     requested_isp_path,
                                     m_impl->device_path)
            : requested_isp_path;
    const CameraIspPath resolved_stream_path = resolve_camera_isp_path(stream_isp_path);
    if (resolved_stream_path.device_path == m_impl->device_path) {
        throw std::invalid_argument("open_stream: stream ISP path resolves to the same device as the parent camera.");
    }

    auto stream = std::make_unique<Camera>();
    if (!stream->init(target_width,
                      target_height,
                      stream_format,
                      m_impl->hdr_enabled,
                      stream_crop_mode,
                      stream_isp_path, m_impl->v4l2_capture->info.sensor_mode, isp_roi)) {
        throw std::runtime_error(
            "open_stream: failed to initialize the requested camera stream. "
            "Open the highest-resolution/main Camera first, then derive smaller streams from it.");
    }
    return stream;
}

Camera& Camera::sub(int target_width,
                    int target_height,
                    const std::string& format,
                    const std::string& crop_mode,
                    const std::string& isp_path,
                    CameraIspRoi isp_roi) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    if (m_impl->v4l2_capture)
        validate_secondary(m_impl->v4l2_capture->info, target_width, target_height);
    close_sub();
    auto stream = open_stream(target_width, target_height, format, crop_mode, isp_path, isp_roi);
    m_impl->sub_camera = std::move(stream);
    return *this;
}

std::pair<ImageBuffer, ImageBuffer> Camera::snapshots() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    if (!m_impl->sub_camera || !m_impl->sub_camera->is_initialized()) {
        throw std::runtime_error("snapshots: sub stream is not configured. Call sub() first.");
    }
    return {snapshot(), m_impl->sub_camera->snapshot()};
}

CameraCaptureInfo Camera::sub_capture_info() const {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    if (!has_sub()) throw std::runtime_error("sub_capture_info: no sub stream.");
    return m_impl->sub_camera->capture_info();
}

std::pair<ImageBuffer, ImageBuffer> Camera::snapshots_sync(bool latest, int max_drop) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    if (!has_sub()) throw std::runtime_error("snapshots_sync: call sub() first.");
    if (max_drop < 0 || max_drop > 64) throw std::invalid_argument("max_drop must be in [0, 64].");
    auto& sub = *m_impl->sub_camera;
    auto& a = *m_impl->v4l2_capture;
    auto& b = *sub.m_impl->v4l2_capture;
    ImageBuffer main_frame, sub_frame;
    if (a.read_frame(&main_frame, latest) || b.read_frame(&sub_frame, latest))
        throw std::runtime_error("snapshots_sync: failed to dequeue both ISP paths.");

    for (int n = 0; ; ++n) {
        const auto ta = a.info.timestamp_us, tb = b.info.timestamp_us;
        const uint64_t delta = ta < tb ? tb - ta : ta - tb;
        // rkisp paths share the ISP frame counter and start-of-frame clock.
        if (ta && tb && delta < 4000 && a.info.sequence == b.info.sequence)
            return {finish_snapshot(std::move(main_frame)), sub.finish_snapshot(std::move(sub_frame))};
        if (n >= max_drop || !ta || !tb || ta == tb)
            throw std::runtime_error("snapshots_sync: no matched ISP frame within the drop budget.");
        auto& stale = ta < tb ? a : b;
        auto& frame = ta < tb ? main_frame : sub_frame;
        frame = ImageBuffer();
        ++stale.info.skipped;
        if (stale.read_frame(&frame))
            throw std::runtime_error("snapshots_sync: failed to catch up the lagging ISP path.");
    }
}

bool Camera::has_sub() const {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->sub_camera && m_impl->sub_camera->is_initialized();
}

void Camera::close_sub() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    if (m_impl->sub_camera) {
        m_impl->sub_camera->release();
        m_impl->sub_camera.reset();
    }
}

void Camera::skip_frames(int num_frames) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    if (!m_impl->initialized.load()) {
        throw std::runtime_error("skip_frames: Camera is not initialized. Please call init() first.");
    }
    if (num_frames <= 0) {
        return;
    }

    for (int i = 0; i < num_frames; ++i) {
        if (m_impl->v4l2_capture->read_frame(nullptr) ||
            (has_sub() && m_impl->sub_camera->m_impl->v4l2_capture->read_frame(nullptr))) {
            VISIONG_LOG_WARN("Camera", "Failed to capture a valid frame while skipping (at frame "
                                           << i + 1 << "/" << num_frames
                                           << "). Stopping the skip process.");
            break;
        }
    }
    VISIONG_LOG_INFO("Camera", "Frame skipping complete.");
}
void Camera::release() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    close_sub();
    if (!m_impl->initialized.load())
        return;
    m_impl->isp_controller.reset();
    if (m_impl->v4l2_capture) {
        m_impl->v4l2_capture->close();
        m_impl->v4l2_capture.reset();
    }
    m_impl->crop_pool.reset();
    m_impl->crop_vir_width = 0;
    m_impl->crop_vir_height = 0;
    m_impl->crop_mb_size = 0;
    m_impl->convert_pool.reset();
    m_impl->initialized = false;
    VISIONG_LOG_INFO("Camera", "Resources released.");
}

std::vector<CameraSensorMode> Camera::sensor_modes() {
    std::lock_guard<std::mutex> lock(g_shared_aiq.mutex);
    rk_aiq_static_info_t meta{};
    if (rk_aiq_uapi2_sysctl_enumStaticMetas(0, &meta) != XCAM_RETURN_NO_ERROR)
        throw std::runtime_error("Sensor enumeration failed.");
    const auto& sensor = meta.sensor_info;
    std::vector<CameraSensorMode> modes;
    const bool gc = std::strstr(sensor.sensor_name, "_gc2093 ");
    for (int i = 0; i < sensor.num && i < SUPPORT_FMT_MAX; ++i) {
        const auto& f = sensor.support_fmt[i];
        if (!f.width || !f.height || !f.fps) continue;
        const SensorWindow* window = nullptr;
        if (gc && !f.hdr_mode)
            for (const auto& w : gc_windows)
                if (f.width == int(w.width) && f.height == int(w.height) && f.fps == int(w.fps)) window = &w;
        const bool known = gc && f.width == 1920 && f.height == 1080;
        bool ready = window ? visiong::camera::gc2093_window_iq(window_dir(*window, "/etc/iqfiles/"), *window)
                            : known && ::access("/etc/iqfiles/gc2093_SIDA209300461_60IRC_F20.bin", R_OK) == 0;
        modes.push_back({window ? window->name : "full", int(f.width), int(f.height), int(f.fps),
                         bool(f.hdr_mode), ready});
    }
    return modes;
}

std::array<int,2> Camera::get_sensor_origin() const {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->initialized ? m_impl->origin : std::array<int,2>{};
}

CameraCaptureInfo Camera::capture_info() const {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->v4l2_capture ? m_impl->v4l2_capture->stats() : CameraCaptureInfo{};
}

bool Camera::is_initialized() const {
    return m_impl->initialized.load();
}
int Camera::get_target_width() const {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->target_width;
}

int Camera::get_target_height() const {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->target_height;
}
int Camera::get_actual_capture_width() const {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->initialized && m_impl->v4l2_capture ? m_impl->v4l2_capture->get_width() : 0;
}
int Camera::get_actual_capture_height() const {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->initialized && m_impl->v4l2_capture ? m_impl->v4l2_capture->get_height() : 0;
}
std::string Camera::get_crop_mode() const {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->crop_mode.label;
}
std::string Camera::get_format() const {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->format_label;
}
bool Camera::is_hdr_enabled() const {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->hdr_enabled;
}
std::string Camera::get_isp_path() const {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->isp_path_label;
}
std::string Camera::get_device_path() const {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->device_path;
}

// ISP Control Methods / ISP 控制方法。
void Camera::set_saturation(int value) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_saturation").set_saturation(value);
}
void Camera::set_contrast(int value) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_contrast").set_contrast(value);
}
void Camera::set_brightness(int value) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_brightness").set_brightness(value);
}
void Camera::set_sharpness(int value) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_sharpness").set_sharpness(value);
}
void Camera::set_hue(int value) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_hue").set_hue(value);
}
void Camera::set_white_balance_mode(const std::string& mode) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_white_balance_mode").set_white_balance_mode(mode);
}
void Camera::set_white_balance_temperature(int temp) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_white_balance_temperature")
        .set_white_balance_temperature(temp);
}
void Camera::set_exposure_mode(const std::string& mode) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_exposure_mode").set_exposure_mode(mode);
}
void Camera::set_exposure_time(float time_s) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_exposure_time").set_exposure_time(time_s);
}
void Camera::set_exposure_gain(int gain) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_exposure_gain").set_exposure_gain(gain);
}
void Camera::set_frame_rate(int fps) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_frame_rate").set_frame_rate(fps);
}
void Camera::set_power_line_frequency(const std::string& mode) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_power_line_frequency").set_power_line_frequency(mode);
}
void Camera::set_flip(bool flip, bool mirror) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    auto& aiq = require_isp_controller(m_impl->isp_controller, "set_flip");
    m_impl->v4l2_capture->set_orientation(aiq, flip, mirror);
}
void Camera::set_spatial_denoise_level(int level) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_spatial_denoise_level").set_spatial_denoise_level(level);
}
void Camera::set_temporal_denoise_level(int level) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_temporal_denoise_level").set_temporal_denoise_level(level);
}

int Camera::get_saturation() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->isp_controller ? m_impl->isp_controller->get_saturation() : -1;
}
int Camera::get_contrast() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->isp_controller ? m_impl->isp_controller->get_contrast() : -1;
}
int Camera::get_brightness() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->isp_controller ? m_impl->isp_controller->get_brightness() : -1;
}
int Camera::get_sharpness() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->isp_controller ? m_impl->isp_controller->get_sharpness() : -1;
}
int Camera::get_hue() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->isp_controller ? m_impl->isp_controller->get_hue() : -1;
}
std::string Camera::get_white_balance_mode() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->isp_controller ? m_impl->isp_controller->get_white_balance_mode() : "error";
}
int Camera::get_white_balance_temperature() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->isp_controller ? m_impl->isp_controller->get_white_balance_temperature() : -1;
}
std::string Camera::get_exposure_mode() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->isp_controller ? m_impl->isp_controller->get_exposure_mode() : "error";
}
float Camera::get_exposure_time() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->isp_controller ? m_impl->isp_controller->get_exposure_time() : -1.0f;
}
CameraExposureInfo Camera::get_exposure_info() const {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    if (m_impl->hdr_enabled) throw std::runtime_error("get_exposure_info requires linear mode");
    return require_isp_controller(m_impl->isp_controller, "get_exposure_info").get_exposure_info();
}

int Camera::get_exposure_gain() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    return m_impl->isp_controller ? m_impl->isp_controller->get_exposure_gain() : -1;
}

void Camera::lock_focus() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "lock_focus").lock_focus();
}

void Camera::unlock_focus() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "unlock_focus").unlock_focus();
}

void Camera::trigger_focus() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "trigger_focus").trigger_focus();
}
void Camera::set_focus_mode(const std::string& mode) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    auto& controller = require_isp_controller(m_impl->isp_controller, "set_focus_mode");

    if (mode == "continuous") {
        controller.set_focus_mode("continuous-picture");
    } else if (mode == "manual") {
        controller.set_focus_mode("manual");
    } else {
        throw std::invalid_argument("Invalid focus mode '" + mode + "'. Use 'continuous' or 'manual'.");
    }
}

void Camera::set_manual_focus(int position) {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    require_isp_controller(m_impl->isp_controller, "set_manual_focus").set_manual_focus_position(position);
}

int Camera::get_focus_position() {
    std::lock_guard<std::recursive_mutex> lock(m_impl->mutex);
    if (!m_impl->isp_controller) {
        VISIONG_LOG_WARN("Camera", "Cannot get focus position, ISP controller is null.");
        return -1;
    }
    return m_impl->isp_controller->get_focus_position();
}
