// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef VISIONG_CORE_CAMERA_H
#define VISIONG_CORE_CAMERA_H

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "visiong/core/ImageBuffer.h"
#include "visiong/core/ExposureInfo.h"

struct CameraImpl;

// Active ISP input coordinates (x, y, width, height), before path scaling.
// A requested region is strict: the output must never silently use another field.
using CameraIspRoi = std::optional<std::array<int, 4>>;

// Reserve a sensor field large enough for a later sub() or open_stream().
using CameraSubSize = std::optional<std::array<int, 2>>;

// Optional top-left in native, unmirrored sensor coordinates. RGGB needs even offsets.
using CameraSensorOrigin = std::optional<std::array<int, 2>>;

struct CameraSensorMode {
    std::string name;
    int width, height, fps;
    bool hdr, iq_ready;
};

// Per-output diagnostics. crop uses the ISP input to the path resizer, in pixels.
struct CameraCaptureInfo {
    std::string crop_backend;
    std::string capture_format;
    std::string yuv_range;  // "full", "limited", "unknown" or empty for packed RGB.
    std::string sensor_mode;
    std::string flip_backend;
    bool hdr = false;
    bool flip = false;
    bool mirror = false;
    int sensor_width = 0;
    int sensor_height = 0;
    int sensor_max_fps = 0;  // From RKAIQ static sensor metadata. Zero means unknown.
    std::array<int, 4> crop{};
    int stride = 0;
    int buffers = 0;
    uint64_t frame_bytes = 0;
    uint64_t sequence = 0;
    uint64_t timestamp_us = 0;
    uint64_t dma_exports = 0;
    uint64_t dma_imports = 0;
    uint64_t cpu_copies = 0;
    uint64_t pressure_copies = 0;
    uint64_t skipped = 0;
    uint64_t damaged = 0;
    uint64_t requeue_errors = 0;
    uint64_t dequeued = 0;
    uint64_t sequence_gaps = 0;
    double capture_fps = 0;  // Last 16 valid DQBUF intervals, including skip().
};

class Camera {
public:
    Camera(int target_width,
           int target_height,
           const std::string& format = "yuv",
           bool hdr_enabled = false,
           const std::string& crop_mode = "auto",
           const std::string& isp_path = "auto");
    // auto preserves the sensor field. Only "window" or an explicit high-rate
    // profile requests a centered sensor window. HDR always keeps full field.
    static std::vector<CameraSensorMode> sensor_modes();
    Camera(int target_width, int target_height, const std::string& format, bool hdr_enabled,
           const std::string& crop_mode, const std::string& isp_path, const std::string& sensor_mode,
           CameraIspRoi isp_roi = std::nullopt, CameraSubSize sub_size = std::nullopt);
    Camera(int target_width, int target_height, const std::string& format, bool hdr_enabled,
           const std::string& crop_mode, const std::string& isp_path, const std::string& sensor_mode,
           CameraIspRoi isp_roi, CameraSubSize sub_size, CameraSensorOrigin sensor_origin);
    Camera();
    ~Camera();

    Camera(const Camera&) = delete;
    Camera& operator=(const Camera&) = delete;
    Camera(Camera&&) = delete;
    Camera& operator=(Camera&&) = delete;

    bool init(int target_width,
              int target_height,
              const std::string& format = "yuv",
              bool hdr_enabled = false,
              const std::string& crop_mode = "auto",
              const std::string& isp_path = "auto");
    bool init(int target_width, int target_height, const std::string& format, bool hdr_enabled,
              const std::string& crop_mode, const std::string& isp_path, const std::string& sensor_mode,
              CameraIspRoi isp_roi = std::nullopt, CameraSubSize sub_size = std::nullopt);
    bool init(int target_width, int target_height, const std::string& format, bool hdr_enabled,
              const std::string& crop_mode, const std::string& isp_path, const std::string& sensor_mode,
              CameraIspRoi isp_roi, CameraSubSize sub_size, CameraSensorOrigin sensor_origin);
    std::array<int,2> get_sensor_origin() const;
    ImageBuffer snapshot();
    ImageBuffer snapshot_latest();
    CameraCaptureInfo capture_info() const;
    Camera& sub(int target_width = 640,
                int target_height = 360,
                const std::string& format = "auto",
                const std::string& crop_mode = "auto",
                const std::string& isp_path = "auto",
                CameraIspRoi isp_roi = std::nullopt);
    std::pair<ImageBuffer, ImageBuffer> snapshots();
    std::pair<ImageBuffer, ImageBuffer> snapshots_sync(bool latest = false, int max_drop = 8);
    CameraCaptureInfo sub_capture_info() const;
    std::unique_ptr<Camera> open_stream(int target_width = 640,
                                        int target_height = 360,
                                        const std::string& format = "auto",
                                        const std::string& crop_mode = "auto",
                                        const std::string& isp_path = "auto",
                                        CameraIspRoi isp_roi = std::nullopt);
    bool has_sub() const;
    void close_sub();
    void skip_frames(int num_frames);
    void skip(int num_frames = 10) { skip_frames(num_frames); }
    void release();
    bool is_initialized() const;

    int get_target_width() const;
    int get_target_height() const;
    int target_width() const { return get_target_width(); }
    int target_height() const { return get_target_height(); }
    int get_actual_capture_width() const;
    int get_actual_capture_height() const;
    int actual_width() const { return get_actual_capture_width(); }
    int actual_height() const { return get_actual_capture_height(); }
    std::string get_crop_mode() const;
    std::string crop_mode() const { return get_crop_mode(); }
    std::string get_format() const;
    std::string format() const { return get_format(); }
    bool is_hdr_enabled() const;
    bool hdr_enabled() const { return is_hdr_enabled(); }
    std::string get_isp_path() const;
    std::string isp_path() const { return get_isp_path(); }
    std::string get_device_path() const;
    std::string device_path() const { return get_device_path(); }

    int get_capture_width() const { return get_actual_capture_width(); }
    int get_capture_height() const { return get_actual_capture_height(); }

    void set_saturation(int value);
    void set_contrast(int value);
    void set_brightness(int value);
    void set_sharpness(int value);
    void set_hue(int value);
    void set_white_balance_mode(const std::string& mode);
    void set_white_balance_temperature(int temp);
    void set_exposure_mode(const std::string& mode);
    void set_exposure_time(float time_s);
    void set_exposure_gain(int gain);
    void set_frame_rate(int fps);
    void set_power_line_frequency(const std::string& mode);
    void set_flip(bool flip, bool mirror);
    void set_spatial_denoise_level(int level);
    void set_temporal_denoise_level(int level);

    void lock_focus();
    void unlock_focus();
    void trigger_focus();
    void set_focus_mode(const std::string& mode);
    void set_manual_focus(int position);
    int get_focus_position();

    int get_saturation();
    int get_contrast();
    int get_brightness();
    int get_sharpness();
    int get_hue();
    std::string get_white_balance_mode();
    int get_white_balance_temperature();
    std::string get_exposure_mode();
    float get_exposure_time();
    int get_exposure_gain();
    CameraExposureInfo get_exposure_info() const;

private:
    ImageBuffer snapshot_impl(bool latest);
    ImageBuffer finish_snapshot(ImageBuffer raw_yuv_frame);
    std::unique_ptr<CameraImpl> m_impl;
};

#endif  // VISIONG_CORE_CAMERA_H
