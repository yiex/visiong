// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <cstdint>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

class ImageBuffer;
class TouchDevice;

namespace visiong {

// A single full-screen page per frame. Controls flow down until row() or at().
// Keep a stable name when changing the title or translating a page.
struct TouchPage {
    std::string name, title, action;
    bool back = false, overlay = false, editing = false;
};

// The provider is called only for visible rows. Indices are zero based.
struct TouchListRow { std::string label, detail, icon; };
using TouchRowProvider = std::function<TouchListRow(int)>;
// The reference must stay valid until the next provider call or the end of gallery().
using TouchImageProvider = std::function<const ImageBuffer&(int)>;
using TouchRegion = std::array<int,4>;  // x, y, w, h. w == 0 means no new selection.

struct TouchStats {
    uint64_t frames = 0, rendered = 0, skipped = 0, partial = 0;
    size_t pixels = 0, glyphs = 0, glyph_bytes = 0, command_bytes = 0, cache_bytes = 0;
    uint64_t render_us = 0;
};

class TouchGUI {
public:
    explicit TouchGUI(int width = 320, int height = 240,
                      const std::string& font = {}, const std::string& characters = {});
    TouchGUI(int width, int height, const std::string& font, const std::string& characters, int font_size);
    ~TouchGUI();
    TouchGUI(const TouchGUI&) = delete;
    TouchGUI& operator=(const TouchGUI&) = delete;

    // Contacts are in image pixels. Empty = lifted. Pass dt in seconds for replay.
    void begin(const TouchPage& page = {},
               const std::vector<std::pair<int,int>>& contacts = {},
               float dt = 0, bool cancelled = false);
    // A framebuffer may letterbox the page. Map physical touches back to its pixels.
    void read(const TouchPage& page, TouchDevice& device, int screen_w = 0, int screen_h = 0);
    void present(ImageBuffer& image);
    // For a retained, exclusively GUI-owned, opaque canvas only. Returns
    // false when there are no changed pixels. External images use present().
    bool present_cached(ImageBuffer& image);
    TouchStats stats() const;
    void cancel() noexcept;
    void set_theme(const std::string& theme);

    // Clear the saved scroll offset for one page, including the current one.
    void reset_scroll(const std::string& page);
    void row(int columns, int height = 0);
    void at(int x, int y, int w, int h);
    void label(const std::string& text, const std::string& align = "left", bool muted = false);
    bool button(const std::string& label, const std::string& icon = {},
                const std::string& style = "normal", bool enabled = true, const std::string& id = {});
    bool checkbox(const std::string& label, bool value, const std::string& id={});
    bool collapse(const std::string& label, bool value, const std::string& id={});
    int radio(const std::vector<std::string>& items, int selected, const std::string& id={});
    int wheel(const std::vector<std::string>& items, int selected, const std::string& id={});
    std::pair<int,int> dpad(const std::string& id={});
    void text(const std::string& value, int max_lines=8, const std::string& align="left", bool muted=false);
    void log(const std::vector<std::string>& lines, int rows=4);
    void spinner(const std::string& label, int phase, const std::string& tone="accent");
    // Histogram bins cover [0,256). A zero region selects the entire image.
    std::vector<int> histogram(const ImageBuffer& source, const std::string& label, int bins=32,
                              int stride=1, const std::string& channel="luma", TouchRegion region={},
                              const std::string& tone="accent");
    int gallery(int count, const TouchImageProvider& fetch, int columns=3, int height=0,
                const std::string& fit="cover", const std::string& id={});
    bool toggle(const std::string& label, bool value, const std::string& id = {});
    float slider(const std::string& label, float value, float low = 0, float high = 100,
                 float step = 1, const std::string& id = {});
    std::pair<double,double> range_slider(const std::string& label, double first, double last,
                double low=0, double high=100, double step=1, const std::string& id={});
    // Fill the current body or consume a preceding at(). Single events on release.
    std::pair<int,int> point(const std::string& id={}); // {-1,-1} while pending
    TouchRegion roi(int min_size=4, const std::string& id={});
    // The source storage is retained only until present/cancel. Do not mutate it
    // during that interval. For select="point" the region is one source pixel.
    TouchRegion image(const ImageBuffer& source, const std::string& fit="contain",
                      const std::string& select={}, int min_size=4, const std::string& id={});
    int list(int count, const TouchRowProvider& row, const std::string& icon={},
             int height=0, const std::string& id={}); // -1 when no row tapped
    int tabs(const std::vector<std::string>& items, int selected, const std::string& id = {});
    void progress(float fraction);
    void toast(const std::string& text);
    bool field(const std::string& label, const std::string& text, const std::string& id = {});
    std::string keyboard(const std::string& hint, const std::string& text, int layout,
                         bool select_all, bool valid, bool sign, bool decimal);

    // Theme colors use packed 0xRRGGBB. Scale 0 selects the display default.
    void configure(const std::string& theme, int accent=-1, int radius=11,
                   int margin=10, int gap=4, float scale=0);
    void columns(const std::vector<int>& weights, int height=0);
    void section(const std::string& title={}, const std::string& detail={});
    void badge(const std::string& label, const std::string& tone="accent", const std::string& icon={});
    void metric(const std::string& label, const std::string& value, const std::string& unit={},
                const std::string& icon={}, const std::string& tone="accent");
    void gauge(const std::string& label, const std::string& text, float fraction,
               const std::string& tone="accent");
    void chart(const std::string& label, const std::string& value, const std::vector<float>& samples,
               float low, float high, const std::string& tone="accent", bool bars=false);
    bool item(const std::string& label, const std::string& detail={}, const std::string& icon={},
              const std::string& tone="accent", bool enabled=true, const std::string& id={});
    bool tile(const std::string& label, const std::string& detail={}, const std::string& icon={},
              const std::string& tone="accent", bool selected=false, bool enabled=true,
              const std::string& id={});
    // -1 for decrement, +1 for increment, 0 for no change. A held key repeats.
    int stepper(const std::string& label, const std::string& value, bool can_dec=true,
                bool can_inc=true, const std::string& id={});
    int swatches(const std::vector<int>& shades, int index, const std::string& id={});
    int nav(const std::vector<std::string>& labels, const std::vector<std::string>& icons={},
            int selected=0, const std::string& id={});
    std::pair<float,float> joystick(float deadzone=.08f, const std::string& id={});
    // Use editing=true in TouchPage for a modal. Picker returns a selection
    // (-1 pending, -2 cancelled) and the scroll offset to reuse next frame.
    std::pair<int,float> picker(const std::string& title, const std::vector<std::string>& options,
                                int selected=0, float offset=-1);
    // 1 accepted, 0 pending, -1 cancelled.
    int confirm(const std::string& title, const std::string& message, const std::string& accept="OK",
                const std::string& cancel="Cancel", bool danger=false);

    bool back() const;
    bool action() const;
    bool held() const;
    float scroll() const;
    std::string swipe() const;

private:
    bool draw(ImageBuffer&,bool cache);
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace visiong
