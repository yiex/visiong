// SPDX-License-Identifier: LGPL-3.0-or-later
#include "modules/internal/gui_touch_panel.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace visiong::gui {
namespace {
Palette touch_palette(int theme,int accent) {
    Palette p{};
    switch (theme) {
    case 1:
        p = {nk_rgb(239,244,248), nk_rgb(255,255,255), nk_rgb(219,231,237),
             nk_rgb(196,211,223), nk_rgb(18,34,49), nk_rgb(71,97,117),
             nk_rgb(0,119,108), nk_rgb(255,255,255), nk_rgb(189,42,63)};
        break;
    case 2: // ocean
        p = {nk_rgb(9,18,36),nk_rgb(20,35,60),nk_rgb(32,52,84),
             nk_rgb(51,72,104),nk_rgb(244,249,255),nk_rgb(157,183,215),
             nk_rgb(113,192,255),nk_rgb(9,25,46),nk_rgb(255,126,148)};
        break;
    case 3: // plum
        p = {nk_rgb(26,19,38),nk_rgb(46,35,65),nk_rgb(71,54,95),
             nk_rgb(88,71,112),nk_rgb(253,248,255),nk_rgb(201,184,224),
             nk_rgb(209,175,255),nk_rgb(39,14,70),nk_rgb(255,142,151)};
        break;
    case 4: // sand
        p = {nk_rgb(246,242,233),nk_rgb(255,253,248),nk_rgb(238,227,206),
             nk_rgb(222,210,189),nk_rgb(57,45,36),nk_rgb(114,96,77),
             nk_rgb(163,69,29),nk_rgb(255,252,245),nk_rgb(174,40,50)};
        break;
    default:
        p = {nk_rgb(14,20,32), nk_rgb(27,38,55), nk_rgb(44,59,80),
             nk_rgb(57,76,98), nk_rgb(242,247,255), nk_rgb(169,189,211),
             nk_rgb(91,231,196), nk_rgb(4,42,40), nk_rgb(255,119,132)};
    }
    if (accent >= 0) {
        p.accent = nk_rgb(accent>>16, (accent>>8)&255, accent&255);
        auto c = p.accent;
        p.ink = c.r*299 + c.g*587 + c.b*114 >= 145000 ?
            nk_rgb(9,17,27) : nk_rgb(255,255,255);
    }
    p.highlight = p.accent;
    if (accent >= 0) {
        // Preserve the chosen RGB for button fills. Keep small glyphs and
        // text readable even with a bright accent on a light panel.
        auto c = p.accent;
        const int luma = (299*c.r+587*c.g+114*c.b)/1000;
        const bool light = theme==1 || theme==4;
        if (light && luma>98) {
            p.highlight=nk_rgb(c.r*98/luma,c.g*98/luma,c.b*98/luma);
        } else if (!light && luma<166) {
            auto lift=[&](int v){return v+(255-v)*(166-luma)/(255-luma);};
            p.highlight=nk_rgb(lift(c.r),lift(c.g),lift(c.b));
        }
    }
    return p;
}

using Rect = struct nk_rect;
bool contains(Rect r, float x, float y) {
    return x >= r.x && x < r.x+r.w && y >= r.y && y < r.y+r.h;
}
nk_color alpha(nk_color color, int a) {
    color.a = static_cast<nk_byte>(a);
    return color;
}
float width(const nk_user_font* font, const std::string& label) {
    return font->width(font->userdata,font->height,label.data(),int(label.size()));
}
void caption(nk_command_buffer* canvas, const nk_user_font* font, Rect r,
             const std::string& label, nk_color color, int align) {
    if (r.w < 1 || r.h < 1 || label.empty()) return;
    const float free = std::max(0.f,r.w-width(font,label));
    const float offset = align < 0 ? 0 : (align > 0 ? free : .5f*free);
    const float x = std::round(r.x+offset), y = std::round(r.y+.5f*(r.h-font->height));
    nk_draw_text(canvas,nk_rect(x,y,std::ceil(r.w-offset),font->height),
                 label.data(),int(label.size()),font,nk_rgba(0,0,0,0),color);
}

std::string number(float value, float step) {
    char text[40];
    int precision = 0;
    double resolution = step;
    while (precision < 5 && std::abs(resolution-std::round(resolution)) > 1e-5) {
        ++precision;
        resolution *= 10;
    }
    std::snprintf(text,sizeof(text),"%.*f",precision,double(value));
    return text;
}
}  // namespace

static float paint_slider(nk_command_buffer* canvas, const nk_user_font* font, Palette p,
                   Rect r, const std::string& label, float value, float lo, float hi, float step,
                   bool adjusting, float initial, float dx, bool absolute) {
    // The graph, readout and label share a single row. Leave the value out
    // before shrinking a short track into an unusable handle.
    const int pad = int(font->height * .56f);
    const bool wide = r.w > font->height*11;
    const int name = label.empty() ? 0 : int(std::min(r.w*(wide ? .315f : .4f),font->height*7));
    const int value_w = wide ? int(std::clamp(std::max(width(font,number(lo,step)),width(font,number(hi,step))) +
                                                pad,2.f*font->height,r.w*.25f)) : 0;
    const int x0 = int(r.x+name+pad*1.6f);
    const int x1 = int(r.x+r.w-value_w-pad*1.6f);
    const int cy = int(r.y+r.h*.5f);
    const int radius = std::max(2,int(std::min(r.h*.32f, font->height*(adjusting ? .59f : .48f))));
    if (x1 > x0 && adjusting) {
        const double range = double(hi)-lo;
        const double t = std::clamp(absolute ? (dx-x0)/double(x1-x0)
            : (double(initial)-lo)/range + dx/double(x1-x0),0.,1.);
        const double v = lo + std::round(t*range/step)*step;
        value = t == 1 ? hi : float(std::clamp(v,double(lo),double(hi)));
    }
    if (name) caption(canvas,font,nk_rect(r.x+pad,r.y,name-pad,r.h),label,p.text,-1);
    if (value_w) caption(canvas,font,nk_rect(r.x+r.w-value_w-pad,r.y,value_w,r.h),
                         number(value,step),adjusting ? p.highlight : p.text,1);
    if (x1 <= x0) return value;
    const int thumb = x0 + int(std::round((x1-x0)*(double(value)-lo)/(double(hi)-lo)));
    const int bar = std::max(2,int(font->height*.15f));
    nk_fill_rect(canvas,nk_rect(x0-bar,cy-bar,x1-x0+2*bar,2*bar),bar,p.edge);
    nk_fill_rect(canvas,nk_rect(x0-bar,cy-bar,thumb-x0+2*bar,2*bar),bar,p.accent);
    auto dot = [&](int size, nk_color color) {
        nk_fill_circle(canvas,nk_rect(thumb-size,cy-size,size*2,size*2),color);
    };
    if (adjusting) dot(radius+4,alpha(p.accent,68));
    dot(radius,p.accent);
    dot(std::max(2,radius-3),nk_rgb(249,254,255));
    return value;
}

int TouchPanel::px(int n) const { return int(std::round(n*scale)); }
void TouchPanel::check() const {
    if (!canvas) throw std::logic_error("[GUI] Touch controls require an active frame");
}
void TouchPanel::scissor(Rect r) {
    clip = r;
    nk_push_scissor(canvas,r);
}
void TouchPanel::fill(Rect r,int radius,nk_color c) {
    if (r.w>0 && r.h>0) nk_fill_rect(canvas,r,radius,c);
}
void TouchPanel::outline(Rect r,int radius,nk_color c) {
    if (r.w>0 && r.h>0) nk_stroke_rect(canvas,r,radius,1,c);
}
void TouchPanel::text(Rect r,const std::string& label,nk_color color,int align) {
    caption(canvas,font,r,label,color,align);
}

void TouchPanel::open(nk_command_buffer* output, const nk_user_font* face, int w, int h, float factor, Pointer input,
                      const std::string& page, bool overlay, const std::string& title,
                      bool back_button, const std::string& action_label, bool editing) {
    if (active()) throw std::logic_error("[GUI] Previous page still open");
    canvas = output;
    font = face;
    screen = nk_rect(0,0,w,h);
    colors = touch_palette(theme_id,accent_rgb);
    scale = scale_override ? scale_override : factor;
    margin = px(pad_margin);
    gap = px(pad_gap);
    const float previous_bottom=nav_drawn && page_id==page ? body.y+body.h : h;
    nav_drawn = false;
    if (input.pressed) repeat_id = range_handle = 0;
    if (input.pressed || input.cancelled || page_id != page) selecting = false;
    if (input.pressed || input.cancelled || !input.down || page_id != page) pad_held = false;
    floating = overlay;
    touch = input;
    view_end=-1;
    if (page_id != page) {
        single_view.clear();
        // Stash only scrolled pages. Bound the number and length of saved
        // names, even when the application uses a changing frame title.
        if (scroll > 0 && page_id.size() <= 256) {
            if (saved_scroll.size() == 16) saved_scroll.erase(saved_scroll.begin());
            saved_scroll.push_back({page_id,scroll,max_scroll});
        }
        page_id = page;
        scroll = max_scroll = 0;
        for (auto it=saved_scroll.begin(); it!=saved_scroll.end(); ++it) {
            if (it->page != page) continue;
            scroll=it->offset;
            max_scroll=it->limit;
            saved_scroll.erase(it);
            break;
        }
        capture.clear();
        captured_slider = false;
        // Do not propagate an in-flight release or fling onto the new page.
        locked = !touch.pressed;
    }
    if (touch.cancelled) locked = true;
    if (touch.pressed) {
        locked = false;
        capture.clear();
        captured_slider = false;
    }
    if (locked) touch = {};
    modal = editing;
    key_touch = editing ? touch : Pointer{};
    if (editing) {
        touch = {};
        capture.clear();
        captured_slider = false;
    }
    capture_seen = false;
    serial = 0;
    col = row_h = 0;
    weights.clear();
    weight_sum = weighted_x = 0;
    cols = 1;
    fixed_next = pinned = go_back = action_clicked = long_press = false;
    scissor(screen);
    if (!overlay) fill(screen,0,colors.bg);

    const int header = (back_button || !title.empty() || !action_label.empty()) ? px(44) : 0;
    if (header) {
        if (overlay) fill(nk_rect(0,0,w,header),0,nk_rgba(8,15,27,204));
        const nk_color fg = overlay ? nk_rgb(249,252,255) : colors.text;
        if (back_button) {
            auto box = nk_rect(0,0,header+gap,header);
            auto b = hit(box,"##back");
            if (b.down) fill(nk_rect(4,3,header-6,header-6),px(10),colors.raised);
            glyph("back",px(22),header/2,px(23),fg);
            go_back = b.clicked;
        }
        const int left = back_button ? header+gap : margin;
        int right = w-margin;
        if (!action_label.empty()) {
            const int width_px = std::min(w/2,std::max(header,int(width(font,action_label))+2*margin));
            auto box = nk_rect(w-width_px,0,width_px,header);
            auto b = hit(box,"##action");
            if (b.down) fill(nk_rect(box.x+2,3,box.w-6,header-6),px(10),colors.raised);
            text(box,action_label,overlay ? fg : colors.highlight);
            action_clicked = b.clicked;
            right = w-width_px-gap;
        }
        text(nk_rect(left,0,right-left,header),title,fg,-1);
    }

    body = nk_rect(0,header,w,std::max(0,h-header));
    scissor(body);
    if (!pad_held && !selecting && contains(body,touch.x0,touch.y0) && touch.y0<previous_bottom &&
        touch.dy != 0 && max_scroll > 0)
        scroll = std::clamp(scroll-touch.dy,0.f,max_scroll);
    cursor = header + (header ? gap : 2*gap);
}

void TouchPanel::reset_scroll(const std::string& page) {
    if (page_id==page) {
        if (active()) reset_after_frame=true;
        else scroll=max_scroll=0;
    }
    saved_scroll.erase(std::remove_if(saved_scroll.begin(),saved_scroll.end(),
        [&](const SavedScroll& v) { return v.page==page; }),saved_scroll.end());
}

void TouchPanel::discard() noexcept {
    sprites.clear();
    single_view.clear();
    selecting=pad_held=false;
    if (reset_after_frame) scroll=max_scroll=0;
    reset_after_frame=false;
    canvas = nullptr;
    font = nullptr;
    capture.clear();
    touch = key_touch = {};
    captured_slider = false;
    locked = true;
}

void TouchPanel::close() {
    check();
    if (col) cursor += row_h + gap;
    if (cursor!=view_end) single_view.clear();
    const int extra = cursor - int(body.y + body.h);
    max_scroll = std::max(0,extra);
    scroll = std::min(scroll,max_scroll);
    if (!modal && max_scroll && body.h > 20) {
        const float h = std::max(12.f,body.h * body.h / (body.h+max_scroll)-2*gap);
        float y = body.y+gap + (body.h-h-2*gap)*scroll / max_scroll;
        scissor(body);
        fill(nk_rect(screen.w-5,std::round(y),3,h),2,alpha(colors.muted,161));
    }
    if (touch.ended || touch.cancelled || !capture_seen) {
        capture.clear();
        pad_held = selecting = false;
    }
    if (reset_after_frame) { scroll=max_scroll=0; reset_after_frame=false; }
    scissor(screen);
    canvas = nullptr;
    font = nullptr;
}

void TouchPanel::at(int x,int y,int w,int h) {
    check();
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384 ||
        x < -16384 || x > 16384 || y < -16384 || y > 16384)
        throw std::invalid_argument("[GUI] Invalid control rectangle");
    fixed = nk_rect(x,y,w,h);
    fixed_next = true;
}

void TouchPanel::row(int columns,int height) {
    check();
    if (columns < 1 || columns > 64 || screen.w - 2*margin - (columns-1)*2*gap < columns ||
        height < 0 || height > 16384)
        throw std::invalid_argument("[GUI] Invalid row dimensions");
    if (col) cursor += row_h+gap;
    weights.clear();
    weight_sum = weighted_x = 0;
    col = 0;
    cols = columns;
    row_h = height;
}

TouchPanel::Rect TouchPanel::next(int height) {
    check();
    long_press = false;
    if (pinned != fixed_next) scissor(fixed_next ? screen : body);
    pinned = fixed_next;
    if (fixed_next) {
        fixed_next = false;
        return fixed;
    }
    if (!row_h) row_h = px(height);
    const int total = std::max(cols,int(screen.w)-2*margin-2*gap*(cols-1));
    const int x = weight_sum ? int64_t(total)*weighted_x/weight_sum : total*col/cols;
    if (weight_sum) weighted_x += weights[col];
    const int end = weight_sum ? int64_t(total)*weighted_x/weight_sum : total*(col+1)/cols;
    const auto r = nk_rect(margin+x+col*2*gap,cursor-std::round(scroll),end-x,row_h);
    if (++col == cols) {
        cursor += row_h + gap;
        col = row_h = 0;
        weight_sum = weighted_x = 0;
        cols = 1;
    }
    return r;
}

TouchPanel::Hit TouchPanel::hit(Rect box,const std::string& id,bool draggable) {
    const int index = ++serial;
    const bool inside = contains(box,touch.x,touch.y) && contains(clip,touch.x,touch.y);
    if (touch.pressed && inside && capture.empty()) {
        capture = id;
        capture_index = index;
    }
    const bool own = !capture.empty() && index == capture_index && capture == id && !touch.cancelled;
    if (own) capture_seen=true;
    if (own && draggable && touch.horizontal) captured_slider = true;
    long_press = own && inside && touch.hold;
    return {own && touch.down && inside && !touch.dy && !touch.horizontal,
            own && inside && touch.tap, own && draggable && touch.horizontal};
}

std::string TouchPanel::swipe() const {
    const float dx = touch.x-touch.x0;
    if (touch.ended && touch.horizontal && !captured_slider && std::abs(dx) >= px(36) &&
        std::abs(dx) > std::abs(touch.y-touch.y0)*1.3f && contains(body,touch.x0,touch.y0))
        return dx < 0 ? "left" : "right";
    return {};
}

void TouchPanel::glyph(const std::string& name, float x, float y, int size, nk_color color) {
    // Icons use a 24-unit grid. No symbol font or per-frame image decoding.
    float s = size/24.f;
    const auto u = [&](int a){return std::round(x+(a-12)*s);};
    const auto v = [&](int a){return std::round(y+(a-12)*s);};
    auto line = [&](int a,int b,int c,int d) {
        nk_stroke_line(canvas,u(a),v(b),u(c),v(d),std::max(1.f,std::round(s*2)),color);
    };
    auto ring = [&](int a,int b,int r,bool solid) {
        Rect rect = nk_rect(u(a-r),v(b-r),2*r*s,2*r*s);
        if (solid) nk_fill_circle(canvas,rect,color);
        else nk_stroke_circle(canvas,rect,std::max(1.f,std::round(s*2)),color);
    };
    auto frame = [&](int a,int b,int w,int h) {
        nk_stroke_rect(canvas,nk_rect(u(a),v(b),w*s,h*s),3*s,std::max(1.f,std::round(s*2)),color);
    };
    if (name == "back") {
        line(14,5,7,12); line(7,12,14,19);
    } else if (name == "erase") {
        line(2,12,8,5); line(8,5,21,5); line(21,5,21,19); line(21,19,8,19); line(8,19,2,12);
        line(11,9,17,15); line(11,15,17,9);
    } else if (name == "space") {
        line(3,10,3,15); line(3,15,21,15); line(21,15,21,10);
    } else if (name == "next") {
        line(9,5,16,12); line(16,12,9,19);
    } else if (name == "close") {
        line(5,5,19,19); line(19,5,5,19);
    } else if (name == "check") {
        line(3,12,9,18); line(9,18,21,5);
    } else if (name == "settings") {
        line(3,6,7,6); line(13,6,21,6); ring(10,6,3,false);
        line(3,17,11,17); line(17,17,21,17); ring(14,17,3,false);
    } else if (name == "gallery") {
        frame(2,3,21,19); ring(8,9,2,true);
        line(4,18,9,13); line(9,13,12,16); line(12,16,17,11); line(17,11,20,14);
    } else if (name == "camera") {
        frame(2,6,21,15); ring(12,13,5,false);
        line(8,5,9,3); line(9,3,15,3); line(15,3,16,5);
    } else if (name == "play") {
        nk_fill_triangle(canvas,u(6),v(3),u(6),v(21),u(21),v(12),color);
    } else if (name == "stop") {
        fill(nk_rect(u(5),v(5),14*s,14*s),2,color);
    } else if (name == "plus" || name == "minus") {
        line(4,12,20,12);
        if (name == "plus") line(12,4,12,20);
    } else if (name == "dot") {
        ring(12,12,5,true);
    } else if (name == "grid") {
        frame(2,2,9,9); frame(14,2,9,9); frame(2,14,9,9); frame(14,14,9,9);
    } else if (name == "save") {
        line(12,3,12,16); line(6,10,12,16); line(18,10,12,16);
        line(3,15,3,21); line(3,21,21,21); line(21,21,21,15);
    } else if (name == "menu") {
        line(3,5,21,5); line(3,12,21,12); line(3,19,21,19);
    } else if (name == "chip" || name == "cpu") {
        frame(5,5,15,15); frame(9,9,7,7);
        for (int a : {8,12,16}) {
            line(a,2,a,5); line(a,19,a,22); line(2,a,5,a); line(19,a,22,a);
        }
    } else if (name == "pulse") {
        line(2,12,7,12); line(7,12,10,4); line(10,4,14,20);
        line(14,20,17,12); line(17,12,22,12);
    } else if (name == "thermometer") {
        ring(10,17,5,false); ring(10,17,2,true);
        line(7,13,7,4); line(7,4,10,2); line(10,2,13,4); line(13,4,13,13);
        line(10,16,10,8); line(16,5,20,5); line(16,9,18,9);
    } else if (name == "power") {
        line(12,2,12,11);
        line(7,5,3,9); line(3,9,3,15); line(3,15,7,20);
        line(7,20,12,21); line(12,21,17,20); line(17,20,21,15);
        line(21,15,21,9); line(21,9,17,5);
    } else if (name == "sun") {
        ring(12,12,5,false);
        line(12,1,12,4); line(12,20,12,23); line(1,12,4,12); line(20,12,23,12);
        line(4,4,6,6); line(18,18,20,20); line(4,20,6,18); line(18,6,20,4);
    } else if (name == "moon") {
        line(11,2,6,4); line(6,4,2,10); line(2,10,3,16); line(3,16,8,21);
        line(8,21,15,21); line(15,21,20,18); line(20,18,22,13);
        line(22,13,17,14); line(17,14,12,12); line(12,12,10,7); line(10,7,11,2);
    } else if (name == "palette") {
        ring(12,12,10,false); ring(6,12,2,true); ring(10,7,2,true);
        ring(16,8,2,true); ring(17,14,2,true);
    } else if (name == "chart") {
        line(3,3,3,21); line(3,21,22,21); line(6,16,11,10);
        line(11,10,15,14); line(15,14,22,5);
    } else if (name == "timer") {
        ring(12,13,9,false); line(9,1,15,1); line(12,1,12,4);
        line(12,13,12,7); line(12,13,16,15); line(19,6,21,4);
    } else if (name == "target") {
        ring(12,12,8,false); ring(12,12,3,true);
        line(12,1,12,6); line(12,18,12,23); line(1,12,6,12); line(18,12,23,12);
    } else if (name == "home") {
        line(2,11,12,2); line(12,2,22,11); line(5,9,5,21); line(19,9,19,21);
        line(5,21,10,21); line(10,21,10,14); line(10,14,14,14); line(14,14,14,21); line(14,21,19,21);
    } else if (name == "bolt") {
        line(14,2,4,14); line(4,14,11,14); line(11,14,10,22);
        line(10,22,20,9); line(20,9,13,9); line(13,9,14,2);
    } else if (name == "wifi") {
        line(1,8,6,5); line(6,5,12,4); line(12,4,18,5); line(18,5,23,8);
        line(5,12,8,10); line(8,10,12,9); line(12,9,16,10); line(16,10,19,12);
        line(8,15,12,13); line(12,13,16,15); ring(12,19,2,true);
    } else if (name == "folder") {
        frame(2,7,21,14); line(3,7,3,4); line(3,4,9,4); line(9,4,12,7);
    } else if (name == "eye") {
        line(1,12,6,6); line(6,6,12,4); line(12,4,18,6); line(18,6,23,12);
        line(1,12,6,18); line(6,18,12,20); line(12,20,18,18); line(18,18,23,12);
        ring(12,12,4,false);
    } else if (name == "lock") {
        frame(4,10,17,13); line(7,9,7,5); line(7,5,10,2);
        line(10,2,14,2); line(14,2,17,5); line(17,5,17,9); line(12,14,12,18);
    } else if (name == "trash") {
        line(3,6,21,6); line(9,3,15,3); line(5,6,6,21); line(6,21,18,21);
        line(18,21,19,6); line(10,10,10,17); line(14,10,14,17);
    } else if (name == "pause") {
        for (int a : {5,14}) fill(nk_rect(u(a),v(4),5*s,16*s),1,color);
    } else if (name == "refresh") {
        line(21,3,21,9); line(21,9,15,9); line(21,9,16,4); line(16,4,9,3);
        line(9,3,4,6); line(4,6,2,10); line(3,21,3,15); line(3,15,9,15);
        line(3,15,8,20); line(8,20,15,21); line(15,21,20,18); line(20,18,22,14);
    } else if (name == "person") {
        ring(12,7,5,false); line(3,21,4,17); line(4,17,8,15); line(8,15,16,15);
        line(16,15,20,17); line(20,17,21,21);
    } else if (name == "warning") {
        line(12,2,1,21); line(1,21,23,21); line(23,21,12,2);
        line(12,9,12,13); ring(12,17,1,true);
    } else throw std::invalid_argument("[GUI] Unknown icon: " + name);
}

void TouchPanel::label(const std::string& label,const std::string& align,bool muted) {
    const auto r = next(30);
    int side = -1;
    if (align == "center" || align == "centered") side = 0;
    else if (align == "right") side = 1;
    else if (align != "left") throw std::invalid_argument("[GUI] Expected left, center or right");
    text(r,label,muted ? colors.muted : colors.text,side);
}

bool TouchPanel::button(const std::string& label,const std::string& icon,const std::string& kind,
                        bool enabled,const std::string& id) {
    const auto r = next(44);
    const auto h = enabled ? hit(r,id) : Hit{};
    const float cx = r.x + .5f*r.w, cy = r.y + .5f*r.h;
    if (kind == "shutter") {
        int radius = int(.5f * std::min(r.w,r.h))-1;
        auto disk = [&](int rad,nk_color c) {
            if (rad > 0) nk_fill_circle(canvas,nk_rect(cx-rad,cy-rad,2*rad,2*rad),c);
        };
        const nk_color white = enabled ? nk_rgb(250,253,255) : colors.muted;
        disk(radius,nk_rgba(9,15,24,166));
        if (radius > 3)
            nk_stroke_circle(canvas,nk_rect(cx-radius,cy-radius,2*radius,2*radius),px(3),white);
        disk(radius-px(h.down ? 9 : 6),h.down ? colors.accent : white);
        return h.clicked;
    }
    const bool primary = kind == "primary", quiet = kind == "quiet";
    const bool glass = kind == "glass" || (floating && kind == "normal");
    if (!primary && !quiet && !glass && kind != "normal" && kind != "danger")
        throw std::invalid_argument("[GUI] Unknown button style: " + kind);
    auto fg = primary ? colors.ink : (kind == "danger" ? colors.danger : colors.text);
    auto bg = primary ? colors.accent : colors.panel;
    if (glass) { fg = nk_rgb(248,252,255); bg = nk_rgba(12,21,35,202); }
    if (!enabled) { fg = alpha(fg,119); bg = alpha(bg,114); }
    if (h.down) { bg = primary ? colors.text : colors.raised; fg = primary ? colors.bg : colors.highlight; }
    const int rounding = glass ? int(std::min(r.h,r.w)*.5f) : corner();
    if (!quiet || h.down) fill(r,rounding,bg);
    if (glass) outline(r,rounding,nk_rgba(255,255,255,52));
    if (icon.empty()) text(r,label,fg);
    else {
        int size = std::min({px(23), int(r.h)-4,int(r.w)-4});
        if (size < 4) return h.clicked;
        if (label.empty()) glyph(icon,cx,cy,size,fg);
        else {
            float tw = std::max(0.f,std::min(width(font,label),r.w-size-4*gap));
            float x = cx - .5f * (size+2*gap+tw);
            glyph(icon,x+size*.5f,cy,size,icon == "dot" ? colors.accent : fg);
            text(nk_rect(x+size+2*gap,r.y,tw+1,r.h),label,fg,-1);
        }
    }
    return h.clicked;
}

bool TouchPanel::field(const std::string& label,const std::string& value,const std::string& id) {
    const auto r = next(44);
    const auto h = hit(r,id);
    fill(r,corner(),h.down ? colors.raised : colors.panel);
    const float left = std::min(.46f*r.w,width(font,label)+2*margin);
    const float right = r.w-left-px(29);
    text(nk_rect(r.x+margin,r.y,left-margin,r.h),label,colors.text,-1);
    text(nk_rect(r.x+left,r.y,right,r.h),value,colors.highlight,1);
    if (r.w>px(28)) glyph("next",r.x+r.w-px(15),r.y+r.h*.5f,px(18),colors.muted);
    return h.clicked;
}

std::string TouchPanel::keyboard(const std::string& hint,const std::string& value,int layout,
                                 bool selected,bool valid,bool sign,bool decimal) {
    check();
    if (layout < 0 || layout > 3 || screen.w<160 || screen.h<160)
        throw std::invalid_argument("[GUI] Touch keyboard requires at least 160 x 160");
    modal = true;
    scissor(screen);
    fill(screen,0,colors.bg);
    const bool numeric = layout == 0;
    const int w = int(screen.w), h = int(screen.h);
    const int gap_px = std::clamp(px(4),2,std::min(w,h)/35);
    const int head = std::min(h/4,px(56)), key_w = std::min({px(46),w/6,head});
    const int top = head+gap_px;
    const int ncol = numeric ? 3 : w < h ? 4 : 7;
    const int nrow = numeric ? 4 : 28/ncol;
    std::string event;
    // Only an up in the same key as the original down may type. Holding
    // delete clears the field once. No control underneath receives events.
    auto key = [&](Rect r,const std::string& id,const std::string& label,
                   const std::string& ico,bool enabled,bool primary=false) {
        const bool inside = enabled && contains(r,key_touch.x0,key_touch.y0) &&
                            contains(r,key_touch.x,key_touch.y) && !key_touch.cancelled;
        const bool pressed = inside && key_touch.down && !key_touch.horizontal && !key_touch.dy;
        if (inside && key_touch.tap) event = id;
        if (inside && id=="@del" && key_touch.hold) event = "@clear";
        auto bg = primary ? colors.accent : (pressed ? colors.raised : colors.panel);
        auto fg = primary ? colors.ink : (pressed ? colors.highlight : colors.text);
        if (pressed && primary) bg = colors.text;
        if (!enabled) { bg = alpha(bg,112); fg = alpha(fg,96); }
        fill(r,px(9),bg);
        if (pressed) outline(r,px(9),colors.accent);
        if (ico.empty()) text(r,label,fg);
        else glyph(ico,r.x+.5f*r.w,r.y+.5f*r.h,
                   std::min({int(r.w)-3,int(r.h)-3,px(22)}),fg);
    };
    const int kw = key_w-gap_px;
    auto header = [&](int x){return nk_rect(x,gap_px,kw,head-gap_px);};
    key(header(gap_px),"@drop","","close",true);
    key(header(w-key_w),"@ok","","check",valid,true);
    key(header(w-key_w*2),"@del","","erase",!value.empty());
    if (!numeric) key(header(w-key_w*3),"@shift",layout==2 ? "AA" : "Aa","",true);
    const int vx = key_w+gap_px;
    const int vw = w-key_w*(numeric ? 2 : 3)-gap_px-vx;
    const bool subtitle = head >= 2*font->height+2*gap_px;
    const int ty = subtitle ? head/2 : gap_px;
    const auto value_box = nk_rect(vx,ty,vw,head-ty);
    if (subtitle) text(nk_rect(vx,0,vw,ty),hint,valid ? colors.muted : colors.danger,-1);
    if (selected) fill(value_box,px(5),alpha(colors.accent,50));
    std::string tail = value;
    // Keep the editable end visible. Drop complete UTF-8 code points.
    while (!tail.empty() && width(font,tail)>vw-2*gap_px) {
        size_t at = 1;
        while (at<tail.size() && (static_cast<unsigned char>(tail[at])&0xc0)==0x80) ++at;
        tail.erase(0,at);
    }
    const auto ink = valid ? colors.text : colors.danger;
    text(nk_rect(vx+gap_px,ty,vw-2*gap_px,head-ty),tail,ink,-1);
    if (!selected) fill(nk_rect(vx+gap_px+width(font,tail)+1,ty+gap_px,px(2),
                                head-ty-2*gap_px),1,valid ? colors.accent : colors.danger);

    static constexpr const char* keys[] = {"123456789-0.", "abcdefghijklmnopqrstuvwxyz",
                                           "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "1234567890_-.@/+:,?!#%&=()"};
    for (int i=0;i<ncol*nrow;++i) {
        const int row=i/ncol, col=i%ncol;
        const int l = col*(w-gap_px)/ncol+gap_px, r=(col+1)*(w-gap_px)/ncol;
        const int y = top+row*(h-top)/nrow, bottom=top+(row+1)*(h-top)/nrow-gap_px;
        const auto box = nk_rect(l,y,r-l,bottom-y);
        if (i==26) key(box," ","","space",true);
        else if (i==27) key(box,"@sym",layout==3 ? "abc" : "123","",true);
        else {
            const std::string letter(1,keys[layout][i]);
            const bool enabled = !numeric || ((letter!="-" || sign) && (letter!="." || decimal));
            key(box,letter,letter,"",enabled);
        }
    }
    return event;
}

bool TouchPanel::toggle(const std::string& label,bool value,const std::string& id) {
    const auto r = next(44);
    const auto h = hit(r,id);
    if (h.clicked) value = !value;
    if (h.down) fill(r,corner(),colors.raised);
    else fill(r,corner(),colors.panel);
    const int height = std::min({px(25),int(r.h)-4,int(r.w/2)});
    const int w = int(height * 1.8f);
    int x = int(r.x+r.w)-margin-w, y = int(r.y+(r.h-height)*.5f);
    text(nk_rect(r.x+margin,r.y,r.w-w-3*margin,r.h),label,colors.text,-1);
    if (height >= 8) {
        fill(nk_rect(x,y,w,height),height/2,value ? colors.accent : colors.edge);
        nk_fill_circle(canvas,nk_rect(x+(value ? w-height : 0)+3,y+3,height-6,height-6),
                       value ? colors.ink : nk_rgb(244,249,255));
    }
    return value;
}

float TouchPanel::slider(const std::string& label,float value,float lo,float hi,float step,
                         const std::string& id) {
    if (!std::isfinite(value) || !std::isfinite(lo) || !std::isfinite(hi) ||
        !std::isfinite(step) || step <= 0 || !(hi>lo) || (double(hi)-lo)/step > 1e9)
        throw std::invalid_argument("[GUI] Expected finite value, min < max and positive step");
    const auto r = next(44);
    auto h = hit(r,id,true);
    value = std::clamp(value,lo,hi);
    if (h.down && touch.pressed) initial = value;
    // Direction is locked before updating. A tap on the track seeks on lift.
    const float label_w = label.empty() ? 0 : std::min(r.w*(r.w > font->height*11 ? .315f : .4f),font->height*7);
    const bool seek = h.clicked && touch.x0 > r.x+label_w;
    fill(r,corner(),h.dragging ? colors.raised : colors.panel);
    return paint_slider(canvas,font,colors,r,label,value,lo,hi,step,h.dragging || seek,
                        initial,seek ? touch.x : touch.x-touch.x0,seek);
}

int TouchPanel::tabs(const std::vector<std::string>& items,int selected,const std::string& id) {
    auto r = next(44);
    if (items.empty() || items.size()>10 || r.w < items.size()*8 ||
        selected < 0 || selected >= int(items.size()))
        throw std::invalid_argument("[GUI] Invalid tab count or selection");
    fill(r,corner(),colors.panel);
    const float w = r.w/items.size();
    const auto h = hit(r,id);
    if (h.clicked) selected = std::clamp(int((touch.x-r.x)/w),0,int(items.size()-1));
    for (int i=0; i<int(items.size()); ++i) {
        const auto cell = nk_rect(r.x+i*w,r.y,w,r.h);
        if (i == selected || (h.down && contains(cell,touch.x,touch.y)))
            fill(nk_rect(cell.x+3,cell.y+3,cell.w-6,cell.h-6),std::max(0,corner()-px(3)),
                 i == selected ? colors.accent : colors.raised);
        text(cell,items[i],i == selected ? colors.ink : colors.text);
    }
    return selected;
}

void TouchPanel::progress(float fraction) {
    if (!std::isfinite(fraction)) throw std::invalid_argument("[GUI] Invalid progress");
    auto r = next(20);
    const int h = std::min(px(8),int(r.h));
    r.y += (r.h-h)/2;
    r.h = h;
    fill(r,h/2,colors.edge);
    r.w *= std::clamp(fraction,0.f,1.f);
    if (r.w >= 1) fill(r,h/2,colors.accent);
}

void TouchPanel::toast(const std::string& message) {
    check();
    const auto prev = clip;
    scissor(screen);
    const float w = std::min(screen.w-2*gap, width(font,message)+2*px(18));
    const auto r = nk_rect((screen.w-w)*.5f,(screen.h-px(36))*.5f,w,px(36));
    fill(r,px(18),nk_rgba(8,17,30,238));
    outline(r,px(18),nk_rgba(255,255,255,50));
    text(r,message,nk_rgb(248,252,255));
    scissor(prev);
}

}  // namespace visiong::gui
