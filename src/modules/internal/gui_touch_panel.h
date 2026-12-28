// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "modules/internal/gui_nuklear_config.h"
#include "modules/internal/gui_touch_input.h"
#include "modules/internal/gui_command_renderer.h"
#include "visiong/modules/TouchGUI.h"

#include <string>
#include <vector>
#include <utility>

namespace visiong::gui {

struct Palette {
    nk_color bg, panel, raised, edge, text, muted, accent, ink, danger;
    nk_color highlight{};
};
class TouchPanel {
public:
    void set_theme(const std::string& theme);
    void configure(const std::string& theme, int accent, int radius, int margin, int gap, float scale);
    void columns(const std::vector<int>& weights, int height);
    void section(const std::string& title, const std::string& detail);
    void badge(const std::string& label,
                const std::string& tone, const std::string& icon);
    void metric(const std::string& label, const std::string& value, const std::string& unit, const std::string& icon, const std::string& tone);
    void gauge(const std::string& label, const std::string& text, float fraction, const std::string& tone);
    void chart(const std::string& label, const std::string& value, const std::vector<float>& samples, float low, float high,
                const std::string& tone, bool bars);
    bool item(const std::string& label, const std::string& detail, const std::string& icon,
                const std::string& tone, bool enabled, const std::string& id);
    bool tile(const std::string& label, const std::string& detail, const std::string& icon,
                const std::string& tone, bool selected, bool enabled, const std::string& id);
    int stepper(const std::string& label, const std::string& value, bool can_dec, bool can_inc, const std::string& id);
    int swatches(const std::vector<int>& shades, int index, const std::string& id);
    int nav(const std::vector<std::string>& labels, const std::vector<std::string>& icons, int selected, const std::string& id);
    std::pair<float,float> joystick(float deadzone, const std::string& id);
    std::pair<int,float> picker(const std::string& title, const std::vector<std::string>& options, int selected, float offset);
    int confirm(const std::string& title, const std::string& message, const std::string& accept, const std::string& cancel, bool danger);

    void open(nk_command_buffer* output, const nk_user_font* face, int w, int h, float scale, Pointer input,
              const std::string& page, bool overlay, const std::string& title,
              bool back, const std::string& action, bool editing);
    void close();
    void discard() noexcept;
    bool active() const { return canvas != nullptr; }

    void reset_scroll(const std::string& page);
    void row(int columns, int height);
    int list(int count, const TouchRowProvider& fetch, const std::string& icon, int height, const std::string& id);
    std::pair<double,double> range_slider(const std::string& label, double first, double last,
                                         double low, double high, double step, const std::string& id);
    TouchRegion pick(bool box, int min_size, const std::string& id);
    TouchRegion image(const ImageBuffer& source, const std::string& fit, const std::string& select,
                      int min_size, const std::string& id);
    std::vector<render::Sprite> sprites;
    void at(int x, int y, int w, int h);
    void label(const std::string& text, const std::string& align, bool muted);
    bool button(const std::string& text, const std::string& icon, const std::string& kind,
                bool enabled, const std::string& id);
    bool field(const std::string& label, const std::string& value, const std::string& id);
    std::string keyboard(const std::string& hint, const std::string& value, int layout,
                         bool selected, bool valid, bool sign, bool decimal);
    bool checkbox(const std::string& label, bool value, const std::string& id);
    bool collapse(const std::string& label, bool value, const std::string& id);
    int radio(const std::vector<std::string>& items, int selected, const std::string& id);
    int wheel(const std::vector<std::string>& items, int selected, const std::string& id);
    std::pair<int,int> dpad(const std::string& id);
    void paragraph(const std::string& value, int max_lines, const std::string& align, bool muted);
    void log(const std::vector<std::string>& lines, int rows);
    void spinner(const std::string& label, int phase, const std::string& tone);
    // Histogram bins cover [0,256). A zero region selects the entire image.
    std::vector<int> histogram(const ImageBuffer& source, const std::string& label, int bins,
                              int stride, const std::string& channel, TouchRegion region,
                              const std::string& tone);
    int gallery(int count, const TouchImageProvider& fetch, int columns, int height,
                const std::string& fit, const std::string& id);
    bool toggle(const std::string& label, bool value, const std::string& id);
    float slider(const std::string& label, float value, float low, float high, float step,
                 const std::string& id);
    int tabs(const std::vector<std::string>& items, int selected, const std::string& id);
    void progress(float fraction);
    void toast(const std::string& message);
    bool back() const { return go_back; }
    bool action() const { return action_clicked; }
    float offset() const { return scroll; }
    bool scrollable() const {
        return !modal && !locked && !pad_held && !selecting && max_scroll > 0 && within(body,touch.x0,touch.y0);
    }
    bool held() const { return long_press; }
    std::string swipe() const;

private:
    using Rect = struct nk_rect;
    struct Hit { bool down; bool clicked; bool dragging; };
    TouchRegion select_region(Rect area, bool box, int min_size, const std::string& id,
                              TouchRegion source_map={});
    void check() const;
    int px(int n) const;
    Rect next(int height);
    Hit hit(Rect box, const std::string& id, bool draggable = false);
    void glyph(const std::string& name, float x, float y, int size, nk_color color);
    void fill(Rect r, int radius, nk_color c);
    void outline(Rect r, int radius, nk_color c);
    void text(Rect r, const std::string& label, nk_color c, int align = 0);
    void scissor(Rect r);
    bool visible(Rect r) const;
    nk_color tone(const std::string& name) const;
    int corner() const { return px(radius); }
    float measure(const std::string&,int size=0) const;
    void type(Rect,const std::string&,nk_color,int align,int size=0);
    void icon_box(Rect,const std::string&,nk_color);
    static bool within(Rect r, float x, float y);

    nk_command_buffer* canvas = nullptr;
    const nk_user_font* font = nullptr;
    Palette colors{};
    Pointer touch{}, key_touch{};
    bool modal = false, nav_drawn = false, pad_held = false;
    int theme_id = 0, accent_rgb = -1, radius = 11, pad_margin = 10, pad_gap = 4;
    std::vector<int> weights;
    int weight_sum = 0, weighted_x = 0;
    float scale_override = 0;
    int repeat_id = 0;
    float repeat_at = 0;
    Rect screen{}, body{}, clip{}, fixed{};
    float scale = 1, scroll = 0, max_scroll = 0;
    int margin = 0, gap = 0, cursor = 0;
    int cols = 1, col = 0, row_h = 0;
    bool go_back = false, action_clicked = false, long_press = false;
    bool floating = false, fixed_next = false, pinned = false;
    bool captured_slider = false, locked = false;
    int capture_index = 0, serial = 0;
    float initial = 0;
    std::string page_id, capture;
    struct SavedScroll { std::string page; float offset, limit; };
    std::vector<SavedScroll> saved_scroll;
    bool reset_after_frame=false;
    struct Window { int stop, first, end, base; };
    Window window(int count,int nrows,int cols,int height,const std::string& id);
    std::string single_view;
    int view_end=-1, wheel_origin=0;
    int range_handle=0;
    float range_anchor=0;
    Rect selection_bounds{};
    TouchRegion selection_map{};
    bool selecting=false, capture_seen=false;
};

}  // namespace visiong::gui
