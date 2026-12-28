// SPDX-License-Identifier: LGPL-3.0-or-later
#include "visiong/modules/TouchGUI.h"
#include "visiong/core/ImageBuffer.h"
#include "visiong/modules/Touch.h"
#include "core/internal/logger.h"
#include "modules/internal/display_geometry.h"
#include "modules/internal/font_support.h"
#include "modules/internal/gui_command_renderer.h"
#include "modules/internal/gui_font.h"
#include "modules/internal/gui_touch_panel.h"

#include <stdexcept>
#include <chrono>
#include <cstdint>

namespace visiong {

struct TouchGUI::Impl {
    int width, height;
    bool overlay = false;
    TouchStats counters;
    std::vector<uint8_t> previous;
    const void* last_buffer = nullptr;
    int last_format = -1;
    gui::TouchInput input;
    gui::TouchPanel panel;
    nk_buffer storage{};
    nk_command_buffer canvas{};
    gui::UiFont dynamic;
    const nk_user_font* face = nullptr;
    nk_font_atlas atlas{};
    int atlas_width = 0, atlas_height = 0;
    std::vector<nk_rune> ranges;
    std::vector<uint8_t> pixels;

    Impl(int w, int h, const std::string& path, const std::string& characters, int font_size)
        : width(w), height(h), input(w,h) {
        nk_font_atlas_init_default(&atlas);
        try {
            if (font_size && (font_size < 12 || font_size > 40))
                throw std::invalid_argument("[GUI] font_size must be 12..40 pixels");
            const auto size = font_size ? float(font_size) : input.font_size();
            if (characters.empty()) face = dynamic.load(size,path.c_str());
            if (!face) bake(path, characters, size);
            gui::render::init(canvas, storage);
        } catch (...) {
            if (atlas.pixel) atlas.temporary.free(atlas.temporary.userdata,atlas.pixel);
            nk_font_atlas_clear(&atlas);
            throw;
        }
    }

    ~Impl() {
        nk_buffer_free(&storage);
        nk_font_atlas_clear(&atlas);
    }

    void bake(const std::string& path, const std::string& characters, float font_size);
};

void TouchGUI::Impl::bake(const std::string& path, const std::string& characters, float font_size) {
    nk_font_atlas_begin(&atlas);
    const visiong::font::FontBlob font_blob = visiong::font::load_font_blob(path);
    VISIONG_LOG_INFO("GUI", "Loading font from: " << font_blob.source);

    if (!characters.empty()) {
        VISIONG_LOG_INFO("GUI", "Pre-defining " << characters.size() << " bytes of UTF-8 chars.");
    } else if (!font_blob.using_embedded) {
        VISIONG_LOG_INFO("GUI", "No pre-defined chars, loading full CJK character set.");
    }

    struct nk_font_config cfg = nk_font_config(font_size);
    cfg.oversample_h = 1;
    cfg.oversample_v = 1;
    cfg.fallback_glyph = '?';

    ranges = visiong::font::build_rune_ranges(
        font_blob,
        characters,
        characters.empty() && !font_blob.using_embedded,
        8192);
    cfg.range = ranges.data();

    nk_font* font = nk_font_atlas_add_from_memory(
        &atlas,
        const_cast<char*>(font_blob.data),
        font_blob.size,
        font_size,
        &cfg);
    if (!font) {
        throw std::runtime_error("[GUI] Fatal: nk_font_atlas_add_from_memory failed.");
    }

    const void* atlas_pixels =
        nk_font_atlas_bake(&atlas, &atlas_width, &atlas_height, NK_FONT_ATLAS_ALPHA8);
    if (!atlas_pixels) {
        throw std::runtime_error(
            "[GUI] Fatal: Failed to bake font atlas (OOM). Use 'predefine_chars' to reduce memory.");
    }

    pixels.assign(
        static_cast<const uint8_t*>(atlas_pixels),
        static_cast<const uint8_t*>(atlas_pixels) + static_cast<size_t>(atlas_width) * atlas_height);

    nk_draw_null_texture null_tex;
    nk_font_atlas_end(&atlas, nk_handle_id(0), &null_tex);
    nk_font_atlas_cleanup(&atlas);
    face = &font->handle;
}

TouchGUI::TouchGUI(int w, int h, const std::string& path, const std::string& characters)
    : TouchGUI(w,h,path,characters,0) {}

TouchGUI::TouchGUI(int w,int h,const std::string& path,const std::string& chars,int size)
    : impl(std::make_unique<Impl>(w,h,path,chars,size)) {}

TouchGUI::~TouchGUI() = default;

void TouchGUI::set_theme(const std::string& name) {
    impl->panel.set_theme(name);
}

void TouchGUI::begin(const TouchPage& page, const std::vector<std::pair<int,int>>& contacts,
                     float dt, bool cancelled) {
    auto& s = *impl;
    if (s.panel.active()) throw std::logic_error("[GUI] Cannot nest frames");
    try {
        const auto pointer = s.input.update(contacts,dt,cancelled);
        gui::render::clear(s.canvas);
        s.overlay = page.overlay;
        s.panel.open(&s.canvas,s.face,s.width,s.height,s.input.scale(),pointer,
                     page.name,page.overlay,page.title,page.back,page.action,page.editing);
    } catch (...) {
        cancel();
        throw;
    }
}

void TouchGUI::read(const TouchPage& page, TouchDevice& device, int screen_w, int screen_h) {
    if (impl->panel.active()) throw std::logic_error("[GUI] Cannot nest frames");
    const auto sample = device.get_touch_points();
    std::vector<std::pair<int,int>> points;
    points.reserve(sample.size());
    if (screen_w || screen_h) {
        const auto fit = DisplayGeometry::fit(impl->width,impl->height,screen_w,screen_h);
        for (const auto& p : sample) points.push_back(fit.map(p.x,p.y));
    } else {
        for (const auto& p : sample) points.emplace_back(p.x,p.y);
    }
    const bool cancelled = device.sample_cancelled();
    // A failed hardware read has unknown contact state. Wait for an explicit
    // lift. A remote cancel already terminates the current contact.
    if (cancelled && points.empty() && !dynamic_cast<FakeTouch*>(&device))
        points.emplace_back(-1,-1);
    begin(page,points,0,cancelled);
}

void TouchGUI::cancel() noexcept {
    impl->previous.clear();
    impl->last_buffer = nullptr;
    impl->panel.discard();
    impl->input.cancel();
}

void TouchGUI::present(ImageBuffer& target) { draw(target,false); }
bool TouchGUI::present_cached(ImageBuffer& target) { return draw(target,true); }
TouchStats TouchGUI::stats() const { return impl->counters; }

bool TouchGUI::draw(ImageBuffer& target,bool cache) {
    auto& s = *impl;
    const auto start = std::chrono::steady_clock::now();
    try {
        if (target.width != s.width || target.height != s.height)
            throw std::invalid_argument("[GUI] Frame image must match page dimensions");
        s.panel.close();
        s.input.allow_scroll(s.panel.scrollable());
        auto& stats = s.counters;
        stats.frames++;
        stats.command_bytes = s.canvas.end;
        if (!target.is_valid()) throw std::invalid_argument("[GUI] Invalid canvas");
        cache = cache && !s.overlay && !s.canvas.begin && s.canvas.end <= 24*1024 &&
                target.format == RK_FMT_BGR888;
        gui::render::Damage dirty{0,0,s.width,s.height};
        if (cache && s.last_buffer && s.last_buffer == target.get_data() && s.last_format == int(target.format))
            dirty = gui::render::changes(s.canvas,s.previous,s.width,s.height);
        // The same image pointer can hold a different camera frame. Always
        // repaint visible image areas, even if every other command is identical.
        dirty=gui::render::include_sprites(dirty,s.panel.sprites);
        stats.pixels = size_t(dirty.w)*dirty.h;
        if (stats.pixels) {
            gui::render::render_commands_to_image(s.canvas,target,s.pixels,s.atlas_width,s.atlas_height,&dirty,s.panel.sprites);
            ++stats.rendered;
            if (dirty.w<s.width || dirty.h<s.height) ++stats.partial;
        } else ++stats.skipped;

        if (cache && (stats.pixels || s.previous.empty())) {
            const auto* data = static_cast<const uint8_t*>(nk_buffer_memory_const(s.canvas.base));
            if (s.canvas.end > s.previous.capacity()) {
                // Do not let geometric vector growth exceed the 24 KiB budget.
                std::vector<uint8_t> exact(s.canvas.end);
                s.previous.swap(exact);
            }
            s.previous.assign(data,data+s.canvas.end);
            s.last_buffer = target.get_data();
            s.last_format = int(target.format);
        } else if (!cache) {
            s.previous.clear();
            s.last_buffer = nullptr;
        }
        s.panel.sprites.clear();
        stats.cache_bytes = s.previous.capacity();
        stats.glyphs = s.dynamic.count();
        stats.glyph_bytes = s.dynamic.bytes() + s.pixels.size();
        stats.render_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now()-start).count();
        return stats.pixels != 0;
    } catch (...) {
        cancel();
        throw;
    }
}

void TouchGUI::configure(const std::string& theme, int accent, int radius, int margin, int gap, float scale) {
    return impl->panel.configure(theme,accent,radius,margin,gap,scale);
}
void TouchGUI::reset_scroll(const std::string& page) { impl->panel.reset_scroll(page); }
bool TouchGUI::checkbox(const std::string& label,bool value,const std::string& id) {
    return impl->panel.checkbox(label,value,id.empty()?"checkbox/"+label:id);
}
bool TouchGUI::collapse(const std::string& label,bool value,const std::string& id) {
    return impl->panel.collapse(label,value,id.empty()?"collapse/"+label:id);
}
int TouchGUI::radio(const std::vector<std::string>& items,int index,const std::string& id) {
    return impl->panel.radio(items,index,id.empty()?"radio":id);
}
int TouchGUI::wheel(const std::vector<std::string>& items,int index,const std::string& id) {
    return impl->panel.wheel(items,index,id.empty()?"wheel":id);
}
std::pair<int,int> TouchGUI::dpad(const std::string& id) {
    return impl->panel.dpad(id.empty()?"dpad":id);
}
void TouchGUI::text(const std::string& value,int max_lines,const std::string& align,bool muted) {
    impl->panel.paragraph(value,max_lines,align,muted);
}
void TouchGUI::log(const std::vector<std::string>& lines,int rows) {
    impl->panel.log(lines,rows);
}
void TouchGUI::spinner(const std::string& label,int phase,const std::string& tone) {
    impl->panel.spinner(label,phase,tone);
}
std::vector<int> TouchGUI::histogram(const ImageBuffer& src,const std::string& label,int bins,
        int stride,const std::string& channel,TouchRegion region,const std::string& tone) {
    return impl->panel.histogram(src,label,bins,stride,channel,region,tone);
}
int TouchGUI::gallery(int count,const TouchImageProvider& fetch,int cols,int height,
                      const std::string& fit,const std::string& id) {
    return impl->panel.gallery(count,fetch,cols,height,fit,id.empty()?"gallery":id);
}
int TouchGUI::list(int count, const TouchRowProvider& rows, const std::string& icon,
                   int height,const std::string& id) {
    return impl->panel.list(count,rows,icon,height,id.empty()?"list":id);
}
std::pair<double,double> TouchGUI::range_slider(const std::string& label,double first,double last,
                double low,double high,double step,const std::string& id) {
    return impl->panel.range_slider(label,first,last,low,high,step,id.empty()?"range/"+label:id);
}
std::pair<int,int> TouchGUI::point(const std::string& id) {
    const auto hit=impl->panel.pick(false,1,id.empty()?"point":id);
    if (!hit[2]) return {-1,-1};
    return {hit[0],hit[1]};
}
TouchRegion TouchGUI::roi(int min_size,const std::string& id) {
    return impl->panel.pick(true,min_size,id.empty()?"roi":id);
}
TouchRegion TouchGUI::image(const ImageBuffer& source,const std::string& fit,
                            const std::string& select,int min_size,const std::string& id) {
    return impl->panel.image(source,fit,select,min_size,id.empty()?"image":id);
}
void TouchGUI::columns(const std::vector<int>& weights, int height) {
    return impl->panel.columns(weights,height);
}
void TouchGUI::section(const std::string& title, const std::string& detail) {
    return impl->panel.section(title,detail);
}
void TouchGUI::badge(const std::string& label, const std::string& tone, const std::string& icon) {
    return impl->panel.badge(label,tone,icon);
}
void TouchGUI::metric(const std::string& label, const std::string& value, const std::string& unit, const std::string& icon, const std::string& tone) {
    return impl->panel.metric(label,value,unit,icon,tone);
}
void TouchGUI::gauge(const std::string& label, const std::string& text, float fraction, const std::string& tone) {
    return impl->panel.gauge(label,text,fraction,tone);
}
void TouchGUI::chart(const std::string& label, const std::string& value, const std::vector<float>& samples, float low, float high, const std::string& tone, bool bars) {
    return impl->panel.chart(label,value,samples,low,high,tone,bars);
}
bool TouchGUI::item(const std::string& label, const std::string& detail, const std::string& icon, const std::string& tone, bool enabled, const std::string& id) {
    return impl->panel.item(label,detail,icon,tone,enabled,id.empty() ? "item/"+label : id);
}
bool TouchGUI::tile(const std::string& label, const std::string& detail, const std::string& icon, const std::string& tone, bool selected, bool enabled, const std::string& id) {
    return impl->panel.tile(label,detail,icon,tone,selected,enabled,id.empty() ? "tile/"+label : id);
}
int TouchGUI::stepper(const std::string& label, const std::string& value, bool can_dec, bool can_inc, const std::string& id) {
    return impl->panel.stepper(label,value,can_dec,can_inc,id.empty() ? "stepper/"+label : id);
}
int TouchGUI::swatches(const std::vector<int>& shades, int index, const std::string& id) {
    return impl->panel.swatches(shades,index,id.empty() ? "swatches" : id);
}
int TouchGUI::nav(const std::vector<std::string>& labels, const std::vector<std::string>& icons, int selected, const std::string& id) {
    return impl->panel.nav(labels,icons,selected,id.empty() ? "nav" : id);
}
std::pair<float,float> TouchGUI::joystick(float deadzone, const std::string& id) {
    return impl->panel.joystick(deadzone,id.empty() ? "joystick" : id);
}
std::pair<int,float> TouchGUI::picker(const std::string& title, const std::vector<std::string>& options, int selected, float offset) {
    return impl->panel.picker(title,options,selected,offset);
}
int TouchGUI::confirm(const std::string& title, const std::string& message, const std::string& accept, const std::string& cancel, bool danger) {
    return impl->panel.confirm(title,message,accept,cancel,danger);
}

void TouchGUI::row(int columns,int height) { impl->panel.row(columns,height); }
void TouchGUI::at(int x,int y,int w,int h) { impl->panel.at(x,y,w,h); }
void TouchGUI::label(const std::string& text,const std::string& align,bool muted) {
    impl->panel.label(text,align,muted);
}
bool TouchGUI::button(const std::string& text,const std::string& icon,const std::string& style,
                      bool enabled,const std::string& id) {
    return impl->panel.button(text,icon,style,enabled,id.empty() ? "button/"+text+"/"+icon : id);
}
bool TouchGUI::toggle(const std::string& text,bool value,const std::string& id) {
    return impl->panel.toggle(text,value,id.empty() ? "switch/"+text : id);
}
float TouchGUI::slider(const std::string& text,float value,float low,float high,float step,
                       const std::string& id) {
    return impl->panel.slider(text,value,low,high,step,id.empty() ? "slider/"+text : id);
}
int TouchGUI::tabs(const std::vector<std::string>& items,int selected,const std::string& id) {
    return impl->panel.tabs(items,selected,id.empty() ? "tabs" : id);
}
bool TouchGUI::field(const std::string& text,const std::string& value,const std::string& id) {
    return impl->panel.field(text,value,id.empty() ? "field/"+text : id);
}
std::string TouchGUI::keyboard(const std::string& hint,const std::string& text,int layout,
                               bool select_all,bool valid,bool sign,bool decimal) {
    return impl->panel.keyboard(hint,text,layout,select_all,valid,sign,decimal);
}
void TouchGUI::progress(float fraction) { impl->panel.progress(fraction); }
void TouchGUI::toast(const std::string& text) { impl->panel.toast(text); }
bool TouchGUI::back() const { return impl->panel.back(); }
bool TouchGUI::action() const { return impl->panel.action(); }
bool TouchGUI::held() const { return impl->panel.held(); }
float TouchGUI::scroll() const { return impl->panel.offset(); }
std::string TouchGUI::swipe() const { return impl->panel.swipe(); }

}  // namespace visiong
