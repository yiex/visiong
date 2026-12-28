// SPDX-License-Identifier: LGPL-3.0-or-later
#include "modules/internal/gui_touch_input.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace visiong::gui {

TouchInput::TouchInput(int w, int h) : width(w), height(h) {
    if (w < 1 || h < 1 || w > 16384 || h > 16384)
        throw std::invalid_argument("[GUI] Invalid display dimensions");
    const float side = std::min(w,h), length = std::max(w,h);
    const float scale = std::clamp(side / 240.f, 1.f, 1.4f);
    // Avoid shrinking touch targets on 320x240 or portrait equivalents.
    const float compact = 1.f - std::clamp(std::max((side-240)/80, (length-320)/120), 0.f, 1.f);
    auto mix = [compact](float big, float small) { return big + (small - big)*compact; };
    factor = mix(scale,1);
    font_px = mix(20*scale,18);
    slop = mix(10*scale,7);
    hold_delay = mix(.45f,.48f);
    min_speed = mix(240*scale,180);
    max_speed = mix(3200*scale,2600);
    deceleration = mix(3600*scale,3000);
}

void TouchInput::cancel() noexcept {
    if (mode != Mode::Idle) mode = Mode::Blocked;
    velocity = 0;
}

void TouchInput::allow_scroll(bool enabled) noexcept {
    scrollable = enabled;
    if (!enabled) velocity = 0;
}

Pointer TouchInput::update(const std::vector<std::pair<int,int>>& contacts, float dt, bool cancelled) {
    if (!std::isfinite(dt) || dt < 0 || dt > 10)
        throw std::invalid_argument("[GUI] Expected dt in seconds between 0 and 10");
    const auto now = Clock::now();
    if (!dt) dt = last == Clock::time_point{} ? 1.f/60.f :
        std::clamp(std::chrono::duration<float>(now-last).count(),.001f,.25f);
    last = now;

    Pointer p;
    const bool down = !contacts.empty();
    const auto [cx,cy] = down ? contacts.front() : std::pair<int,int>{};
    // An extra finger, a lost sample or an edge exit cancels the whole gesture.
    // A remaining finger cannot trigger a tap until all contacts have left.
    if (cancelled || contacts.size() > 1 || cx < 0 || cy < 0 || cx >= width || cy >= height) {
        velocity = 0;
        mode = down ? Mode::Blocked : Mode::Idle;
        p.cancelled = true;
        return p;
    }
    if (down) {
        if (mode == Mode::Idle) {
            // Touching a moving page brakes it without pressing a button.
            mode = std::abs(velocity) > min_speed ? Mode::Blocked : Mode::Tap;
            p.pressed = mode == Mode::Tap;
            velocity = duration = 0;
            x0 = x = float(cx);
            y0 = y = float(cy);
        } else if (mode != Mode::Blocked) {
            const float dx = cx-x0, dy = cy-y0, delta = cy-y;
            const bool first = mode == Mode::Tap;
            if (first && dx*dx + dy*dy > slop*slop)
                mode = std::abs(dy) > std::abs(dx) ? Mode::Scroll : Mode::Horizontal;
            duration = std::min(duration+dt,86400.f);
            if (mode == Mode::Tap && duration >= hold_delay) {
                mode = Mode::Hold;
                p.hold = true;
            }
            // A user may rest on a thumb before sliding it. Keep holds
            // separate on lift so a long press never becomes a page swipe.
            if (mode == Mode::Hold && std::abs(dx)>slop && std::abs(dx)>std::abs(dy))
                mode=Mode::HeldHorizontal;
            if (mode == Mode::Scroll) {
                p.dy = first ? dy : delta;
                const float speed = delta/std::max(.004f,dt);
                velocity = std::clamp(velocity*(delta ? .58f : .24f) + speed*.42f, -max_speed,max_speed);
            }
            x = float(cx);
            y = float(cy);
        }
        p.down = mode != Mode::Blocked;
        p.cancelled = !p.down;
        p.horizontal = mode == Mode::Horizontal || mode == Mode::HeldHorizontal;
    } else if (mode != Mode::Idle) {
        p.ended = true;
        p.horizontal = mode == Mode::Horizontal;
        p.tap = mode == Mode::Tap;
        p.cancelled = mode == Mode::Blocked;
        if (!scrollable || mode != Mode::Scroll || std::abs(velocity) < min_speed) velocity = 0;
        mode = Mode::Idle;
    } else if (velocity != 0) {
        const float physics_dt = std::min(dt,.05f);
        const float speed = std::abs(velocity);
        const float next = std::max(0.f,speed-deceleration*physics_dt);
        p.dy = std::copysign(.5f*(speed+next)*physics_dt,velocity);
        velocity = next > 1 ? std::copysign(next,velocity) : 0;
    }
    p.duration = duration;
    p.x = x; p.y = y;
    p.x0 = x0; p.y0 = y0;
    return p;
}

}  // namespace visiong::gui
