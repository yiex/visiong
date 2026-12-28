// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <chrono>
#include <utility>
#include <vector>

namespace visiong::gui {

// One contact drives the page. dy follows the finger, not the content.
struct Pointer {
    float x = 0, y = 0, x0 = 0, y0 = 0, dy = 0, duration = 0;
    bool pressed = false, down = false, tap = false, hold = false;
    bool horizontal = false, ended = false, cancelled = false;
};

class TouchInput {
public:
    TouchInput(int width, int height);
    Pointer update(const std::vector<std::pair<int,int>>& contacts, float dt, bool cancelled);
    void cancel() noexcept;
    void allow_scroll(bool enabled) noexcept;
    float scale() const { return factor; }
    float font_size() const { return font_px; }

private:
    using Clock = std::chrono::steady_clock;
    enum class Mode { Idle, Tap, Hold, Horizontal, HeldHorizontal, Scroll, Blocked };
    Mode mode = Mode::Idle;
    Clock::time_point last{};
    int width, height;
    float factor, font_px, slop, hold_delay, min_speed, max_speed, deceleration;
    float x0 = 0, y0 = 0, x = 0, y = 0, duration = 0, velocity = 0;
    bool scrollable = false;
};

}  // namespace visiong::gui
