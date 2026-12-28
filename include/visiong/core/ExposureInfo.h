// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

// One RKAIQ exposure query. These are the most recent linear AE statistics,
// not metadata attached to the ImageBuffer in a downstream queue.
struct CameraExposureInfo {
    float time_s = 0;
    float analog_gain = 0;
    float digital_gain = 0;
    float isp_gain = 0;
    float mean_luma = 0;
    float reported_fps = 0;
    bool converged = false;
    bool at_limit = false;
};
