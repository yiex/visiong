// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <limits>
#include <cstdint>
#include <cstring>
#include <linux/videodev2.h>
#include <sys/ioctl.h>

namespace visiong::camera {

inline bool same_rect(const v4l2_rect& a, const v4l2_rect& b) {
    return a.left == b.left && a.top == b.top && a.width == b.width && a.height == b.height;
}

// All coordinates are in the *output of the shared ISP*, before each path's
// resizer. Do not change the sensor or the ISP subdevice's IQ/statistics window.
inline v4l2_rect centered_crop(const v4l2_rect& bounds, unsigned width, unsigned height,
                               unsigned legacy_width, unsigned legacy_height, bool automatic) {
    if (!width || !height || !legacy_width || !legacy_height ||
        width > bounds.width || height > bounds.height ||
        width > legacy_width || height > legacy_height || bounds.left < 0 || bounds.top < 0)
        return {};
    auto even = [](uint64_t numerator, unsigned denominator) -> unsigned {
        return static_cast<unsigned>((numerator + denominator) / (2ULL * denominator) * 2);
    };
    auto r = bounds;
    if (automatic) {
        // Use the actual output aspect, without the old 16-pixel intermediate
        // rounding (e.g. 1920x1080 -> 1440x1080 -> 640x480).
        if (uint64_t(bounds.width) * height > uint64_t(bounds.height) * width)
            r.width = even(uint64_t(bounds.height) * width, height);
        else
            r.height = even(uint64_t(bounds.width) * height, width);
    } else {
        // A user-specified ratio describes the intermediate canvas. Preserve
        // the old field of view, including intentional non-square scaling.
        r.width = even(uint64_t(bounds.width) * width, legacy_width);
        r.height = even(uint64_t(bounds.height) * height, legacy_height);
    }
    if (r.width < width || r.height < height || r.width > bounds.width || r.height > bounds.height)
        return {};
    r.left += static_cast<int>((bounds.width - r.width) / 2) & ~1;
    r.top += static_cast<int>((bounds.height - r.height) / 2) & ~1;
    return r;
}

inline bool valid_roi(const std::array<int, 4>& r, int width, int height) {
    return r[0] >= 0 && r[1] >= 0 && r[2] >= width && r[3] >= height &&
           r[2] > 0 && r[3] > 0 && !((r[0] | r[1] | r[2] | r[3]) & 1);
}

inline v4l2_rect roi_bounds(const v4l2_rect& bounds, const std::array<int, 4>& r) {
    if (!valid_roi(r, 1, 1) || r[0] < bounds.left || r[1] < bounds.top)
        return {};
    // Widen before adding. Keep even the far edge representable for dcrop.
    const int64_t right = int64_t(r[0]) + r[2], bottom = int64_t(r[1]) + r[3];
    if (right > int64_t(bounds.left) + bounds.width || bottom > int64_t(bounds.top) + bounds.height ||
        right > std::numeric_limits<int>::max() || bottom > std::numeric_limits<int>::max())
        return {};
    return {r[0], r[1], static_cast<unsigned>(r[2]), static_cast<unsigned>(r[3])};
}

inline bool is_isp_path(const v4l2_capability& caps) {
    const char* card = reinterpret_cast<const char*>(caps.card);
    const auto match = [card](const char* name) {
        return std::strncmp(card, name, sizeof(v4l2_capability::card)) == 0;
    };
    return match("rkisp_mainpath") || match("rkisp_selfpath") || match("rkisp_bypasspath");
}

// RKISP remembers dcrop across close, including after a killed client. Reset
// stale rectangles before a full-frame request and undo our own changes on
// close. Only write after successfully acquiring the V4L2 buffer queue.
class OutputSelection {
public:
    bool query(int fd) {
        known_ = get(fd, V4L2_SEL_TGT_CROP_BOUNDS, &bounds) && get(fd, V4L2_SEL_TGT_CROP, &active)
                 && bounds.width && bounds.height;
        return known_;
    }

    bool apply(int fd, const v4l2_rect& wanted) {
        if (!known_ || !wanted.width || !wanted.height) return false;
        if (!same_rect(active, wanted)) {
            v4l2_selection sel{};
            sel.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            sel.target = V4L2_SEL_TGT_CROP;
            sel.r = wanted;
            const bool set = ioctl(fd, VIDIOC_S_SELECTION, &sel) == 0;
            // Drivers can silently align, clamp or ignore a request.
            if (!get(fd, V4L2_SEL_TGT_CROP, &active)) {
                active = {};
                return false;
            }
            if (!set || !same_rect(sel.r, wanted)) return false;
        }
        return same_rect(active, wanted);
    }

    bool verify(int fd) const {
        v4l2_rect current{};
        return !known_ || (get(fd, V4L2_SEL_TGT_CROP, &current) && same_rect(active, current));
    }

    bool reset(int fd) { return !known_ || apply(fd, bounds); }
    bool cropped() const { return known_ && !same_rect(bounds, active); }
    v4l2_rect bounds{};
    v4l2_rect active{};

private:
    static bool get(int fd, unsigned target, v4l2_rect* rect) {
        v4l2_selection sel{};
        // The selection API uses VIDEO_CAPTURE even for this MPLANE node.
        sel.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        sel.target = target;
        if (ioctl(fd, VIDIOC_G_SELECTION, &sel)) return false;
        *rect = sel.r;
        return true;
    }
    bool known_ = false;
};

} // namespace visiong::camera
