// SPDX-License-Identifier: LGPL-3.0-or-later
#include "modules/internal/gui_touch_panel.h"
#include "modules/internal/gui_font.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace visiong::gui {
namespace {
using Box = struct nk_rect;
nk_color translucent(nk_color c,int a) { c.a = nk_byte(a); return c; }
nk_color mix(nk_color a,nk_color b,unsigned t) {
    auto channel = [=](int x,int y) { return (x*(255-t)+y*t+127)/255; };
    return nk_rgb(channel(a.r,b.r),channel(a.g,b.g),channel(a.b,b.b));
}
int theme_index(const std::string& theme) {
    const char* names[] = {"dark","light","ocean","plum","sand"};
    for (int i=0;i<5;++i) if (theme == names[i]) return i;
    throw std::invalid_argument("[GUI] Choose dark, light, ocean, plum or sand");
}
Box inset(Box r,float x,float y) {
    return nk_rect(r.x+x,r.y+y,std::max(0.f,r.w-x*2),std::max(0.f,r.h-y*2));
}
} // namespace

void TouchPanel::set_theme(const std::string& theme) {
    if (active()) throw std::logic_error("[GUI] Set the theme between frames");
    theme_id = theme_index(theme);
}
void TouchPanel::configure(const std::string& theme,int accent,int rounding,int padding,int space,float factor) {
    if (active()) throw std::logic_error("[GUI] Configure the page between frames");
    if (accent < -1 || accent > 0xffffff || rounding < 0 || rounding > 32 ||
        padding < 0 || padding > 48 || space < 0 || space > 24 || !std::isfinite(factor) ||
        (factor && (factor < .65f || factor > 2.5f)))
        throw std::invalid_argument("[GUI] Invalid color, rounding, margins or scale");
    set_theme(theme);
    accent_rgb = accent;
    radius = rounding;
    pad_margin = padding;
    pad_gap = space;
    scale_override = factor;
}

void TouchPanel::columns(const std::vector<int>& ratios,int height) {
    row(int(ratios.size()),height);
    int sum = 0;
    for (int n : ratios) {
        if (n < 1 || n > 1000) throw std::invalid_argument("[GUI] Column weights must be 1..1000");
        sum += n;
    }
    if ((int(screen.w)-2*margin-2*gap*(cols-1))* *std::min_element(ratios.begin(),ratios.end()) < sum)
        throw std::invalid_argument("[GUI] Weighted column would be empty");
    weights = ratios;
    weight_sum = sum;
}
bool TouchPanel::visible(Rect r) const {
    return r.w>0 && r.h>0 && r.x<clip.x+clip.w && r.y<clip.y+clip.h &&
           r.x+r.w>clip.x && r.y+r.h>clip.y;
}
bool TouchPanel::within(Rect r,float x,float y) {
    return x>=r.x && x<r.x+r.w && y>=r.y && y<r.y+r.h;
}
nk_color TouchPanel::tone(const std::string& name) const {
    const bool light = theme_id == 1 || theme_id == 4;
    if (name.empty() || name=="accent") return colors.highlight;
    if (name=="text") return colors.text;
    if (name=="muted") return colors.muted;
    if (name=="danger") return colors.danger;
    if (name=="success") return light ? nk_rgb(12,123,77) : nk_rgb(97,225,154);
    if (name=="warning") return light ? nk_rgb(161,87,12) : nk_rgb(255,194,91);
    if (name=="info") return light ? nk_rgb(31,98,184) : nk_rgb(113,190,255);
    if (name=="violet") return light ? nk_rgb(111,65,191) : nk_rgb(191,160,252);
    throw std::invalid_argument("[GUI] Unknown tone: "+name);
}
float TouchPanel::measure(const std::string& text,int variant) const {
    auto face = UiFont::variant(font,variant);
    return face->width(face->userdata,face->height,text.data(),int(text.size()));
}

// Text boxes truncate at a complete UTF-8 glyph. Keep the fallback font
// usable on boards without the bundled Chinese typeface.
void TouchPanel::type(Rect box,const std::string& text,nk_color fg,int align,int size) {
    if (text.empty() || !visible(box)) return;
    auto face = UiFont::variant(font,size);
    if (face->height > box.h+2 && size != 1) face=UiFont::variant(font,1);
    const char* str = text.data();
    int count=int(text.size());
    auto width = [&](const char *s,int n){return face->width(face->userdata,face->height,s,n);};
    float len = width(str,count);
    std::string trimmed;
    if (len > box.w) {
        const char* ellipsis = "…";
        const float limit=box.w-width(ellipsis,3);
        if (limit < 1) return;
        int i=0;
        float pos=0;
        while (i<count) {
            nk_rune rune;
            const int n=nk_utf_decode(str+i,&rune,count-i);
            if (n<=0) break;
            pos+=width(str+i,n);
            if (pos>limit) break;
            i+=n;
        }
        trimmed.assign(str,i);
        trimmed+=ellipsis;
        str=trimmed.data();
        count=int(trimmed.size());
        len=width(str,count);
    }
    float x = box.x+std::max(0.f,box.w-len)*(align>0 ? 1 : align<0 ? 0 : .5f);
    float y = box.y+(box.h-face->height)/2;
    nk_draw_text(canvas,nk_rect(std::round(x),std::round(y),std::ceil(len)+1,face->height),
                 str,count,face,nk_rgba(0,0,0,0),fg);
}

void TouchPanel::icon_box(Rect r,const std::string& icon,nk_color fg) {
    if (icon.empty() || r.w<px(12) || r.h<px(12)) return;
    fill(r,std::min(corner(),px(10)),mix(colors.panel,fg,35));
    glyph(icon,r.x+r.w/2,r.y+r.h/2,int(std::min(r.w,r.h)*.69f),fg);
}

void TouchPanel::section(const std::string& title,const std::string& detail) {
    auto r = next(29);
    if (!visible(r)) return;
    if (title.empty() && detail.empty()) {
        fill(nk_rect(r.x,r.y+r.h*.5f,r.w,1),0,colors.edge);
        return;
    }
    int left = std::min(int(r.w*.71f),int(std::ceil(measure(title,1)))+1);
    int right = std::min(int(r.w)-left-px(5),int(std::ceil(measure(detail,1)))+1);
    if (detail.empty()) { left = std::min(int(r.w),int(std::ceil(measure(title,1)))+1); right=0; }
    type(nk_rect(r.x,r.y,left,r.h),title,colors.muted,-1,1);
    type(nk_rect(r.x+r.w-right,r.y,right,r.h),detail,colors.highlight,1,1);
    if (r.w > left+right+px(22))
        fill(nk_rect(r.x+left+px(8),std::round(r.y+r.h*.5f),r.w-left-right-px(16),1),0,colors.edge);
}

void TouchPanel::badge(const std::string& label,const std::string& name,const std::string& icon) {
    const auto color = tone(name);
    auto r=next(28);
    if (!visible(r)) return;
    const int h=std::min(int(r.h),px(25));
    const int ico = icon.empty()?0:std::min(h,px(20));
    const int w=std::min(int(r.w),int(std::ceil(measure(label,1)))+px(21)+ico);
    auto b=nk_rect(r.x,r.y+(r.h-h)/2,w,h);
    fill(b,h/2,mix(colors.bg,color,39));
    if (ico && w>=ico) glyph(icon,b.x+px(7)+ico/2,b.y+b.h/2,ico-px(4),color);
    type(nk_rect(b.x+ico+px(5),b.y,b.w-ico-px(10),b.h),label,color,0,1);
}

void TouchPanel::metric(const std::string& label,const std::string& value,const std::string& unit,
                        const std::string& icon,const std::string& name) {
    auto r = next(75);
    auto color = tone(name);
    if (!visible(r)) return;
    fill(r,corner(),colors.panel);
    auto b = inset(r,px(11),px(6));
    if (b.w<4 || b.h<8) return;
    const float top = label.empty()?0:std::min(float(px(22)),b.h*.42f);
    bool ico = top>12 && b.w>px(65) && !icon.empty();
    if (ico) glyph(icon,b.x+px(9),b.y+top/2,px(17),color);
    const int dx = ico?px(24):0;
    type(nk_rect(b.x+dx,b.y,b.w-dx,top),label,colors.muted,-1,1);
    const float unitw = unit.empty()?0:std::ceil(measure(unit,1))+1;
    int size = measure(value,2)+unitw+px(5)<=b.w ? 2 : 0;
    float valw = std::min(b.w,std::ceil(measure(value,size))+1);
    type(nk_rect(b.x,b.y+top,valw,b.h-top),value,color,-1,size);
    if (unitw && b.w-valw>unitw)
        type(nk_rect(b.x+valw+px(4),b.y+top+(size==2?px(5):0),b.w-valw-px(4),b.h-top),
             unit,colors.muted,-1,1);
}

bool TouchPanel::item(const std::string& label,const std::string& detail,const std::string& icon,
                      const std::string& name,bool enabled,const std::string& id) {
    auto r=next(49);
    auto h=enabled?hit(r,id):Hit{};
    auto fg=enabled?tone(name):colors.muted;
    if (!visible(r)) return false;
    fill(r,corner(),h.down ? colors.raised:colors.panel);
    auto b=inset(r,px(9),0);
    float side=std::min(float(px(33)),r.h-px(6));
    bool ico=!icon.empty() && r.w>=px(100);
    if (ico) icon_box(nk_rect(b.x,b.y+(b.h-side)/2,side,side),icon,fg);
    float start=ico ? side+px(9):px(2);
    if (b.w>px(34)) glyph("next",b.x+b.w-px(7),r.y+r.h/2,px(16),colors.muted);
    float width=std::max(0.f,b.w-start-px(19));
    float right=detail.empty()?0:std::min(width*.52f,measure(detail,1)+2);
    type(nk_rect(b.x+start,r.y,width-right-px(5),r.h),label,enabled?colors.text:colors.muted,-1);
    type(nk_rect(b.x+b.w-px(19)-right,r.y,right,r.h),detail,fg,1,1);
    return h.clicked;
}

bool TouchPanel::tile(const std::string& label,const std::string& detail,const std::string& icon,
                      const std::string& name,bool selected,bool enabled,const std::string& id) {
    auto r=next(90);
    auto h=enabled?hit(r,id):Hit{};
    const auto fg=enabled?tone(name):colors.muted;
    if (!visible(r)) return false;
    fill(r,corner(),h.down?colors.raised:selected?mix(colors.panel,fg,35):colors.panel);
    if (selected) outline(r,corner(),mix(colors.edge,fg,190));
    auto b=inset(r,px(11),px(7));
    float title=std::min(float(px(23)),b.h);
    const bool sub=!detail.empty() && b.h>=px(55);
    float bottom=b.y+b.h-(sub?px(18):0);
    float space=bottom-title-b.y;
    int size=std::min({px(27),int(space)-1,int(b.w)});
    if (size>=px(12)) {
        if (!icon.empty()) glyph(icon,b.x+size/2,b.y+size/2,size,fg);
        if (b.w>px(47)) glyph(selected?"check":"next",b.x+b.w-px(7),b.y+size/2,px(15),
                               selected?fg:colors.muted);
    }
    type(nk_rect(b.x,bottom-title,b.w,title),label,enabled?colors.text:colors.muted,-1);
    if (sub) type(nk_rect(b.x,bottom,b.w,px(18)),detail,colors.muted,-1,1);
    return h.clicked;
}

void TouchPanel::gauge(const std::string& label,const std::string& value,float fraction,
                       const std::string& name) {
    if (!std::isfinite(fraction)) throw std::invalid_argument("[GUI] Expected a finite gauge value");
    auto r=next(121);
    const auto fg=tone(name);
    if (!visible(r)) return;
    fill(r,corner(),colors.panel);
    auto box=inset(r,px(8),px(7));
    float title=label.empty()?0:std::min(box.h*.3f,float(px(21)));
    float d=std::min(box.w,(box.h-title)*1.13f);
    if (d>=px(28)) {
        const float stroke=std::max(2.f,std::round(d*.078f));
        const float radius=(d-stroke)/2;
        const float cx=box.x+box.w/2, cy=box.y+(box.h-title)*.55f;
        constexpr float start=2.35619449f, sweep=4.71238898f;
        nk_stroke_arc(canvas,std::round(cx),std::round(cy),std::round(radius),
                      start,start+sweep,stroke,colors.raised);
        nk_stroke_arc(canvas,std::round(cx),std::round(cy),std::round(radius),
                      start,start+sweep*std::clamp(fraction,0.f,1.f),stroke,fg);
        type(nk_rect(cx-.375f*d,cy-.21f*d,.75f*d,.46f*d),value,colors.text,0,
             measure(value,2)<=d*.75f?2:0);
    } else {
        type(nk_rect(box.x,box.y,box.w,box.h-title),value,fg,0,1);
    }
    type(nk_rect(box.x,box.y+box.h-title,box.w,title),label,colors.muted,0,1);
}

void TouchPanel::chart(const std::string& label,const std::string& value,const std::vector<float>& data,
                       float low,float high,const std::string& name,bool bars) {
    if (!std::isfinite(low) || !std::isfinite(high) || low>=high || data.size()>192 ||
        !std::all_of(data.begin(),data.end(),[](float x){return std::isfinite(x);}))
        throw std::invalid_argument("[GUI] Chart expects up to 192 finite samples and low < high");
    const auto fg=tone(name);
    const int n=int(data.size());
    auto r=next(115);
    if (!visible(r)) return;
    fill(r,corner(),colors.panel);
    auto b=inset(r,px(11),px(8));
    const float title=value.empty()&&label.empty()?0:std::min(float(px(25)),.42f*b.h);
    const float readout=std::min(b.w*(label.empty()?1.f:.54f),measure(value,1)+1);
    type(nk_rect(b.x,b.y,b.w-readout-px(4),title),label,colors.muted,-1,1);
    type(nk_rect(b.x+b.w-readout,b.y,readout,title),value,fg,1,1);
    b.y+=title+px(4); b.h-=title+px(7);
    b.x+=px(2); b.w-=px(4);
    if (b.w<6 || b.h<4) return;
    for (float dy : {0.f,.5f,1.f})
        fill(nk_rect(b.x,std::round(b.y+dy*b.h),b.w,1),0,colors.raised);
    if (!n) return;
    float x=0,y=0, points[192*2];
    for (int i=0;i<n;++i) {
        float t=float(std::clamp((double(data[i])-low)/(double(high)-low),0.,1.));
        float yy=std::round(b.y+(1-t)*b.h);
        if (bars) {
            const auto x0=std::round(b.x+b.w*i/n);
            const auto x1=std::round(b.x+b.w*(i+1)/n);
            if (x1<=x0 || !t) continue;
            const auto width=std::max(1.f,x1-x0-std::min(float(px(4)),std::floor((x1-x0)*.24f)));
            fill(nk_rect(x0,yy,width,std::max(1.f,b.y+b.h-yy)),std::min(px(3),int(width/2)),
                 i+1==n?fg:mix(colors.panel,fg,164));
        } else {
            const float xx=std::round(b.x+(n>1?b.w*i/(n-1):b.w*.5f));
            points[i*2]=x=xx; points[i*2+1]=y=yy;
        }
    }
    if (!bars) {
        nk_stroke_polyline(canvas,points,n,std::max(1,px(2)),fg);
        int radius=px(3);
        nk_fill_circle(canvas,nk_rect(x-radius,y-radius,2*radius,2*radius),fg);
    }
}

int TouchPanel::stepper(const std::string& label,const std::string& value,bool can_dec,bool can_inc,
                        const std::string& id) {
    auto r=next(54);
    const int side=std::min({int(r.h),px(52),int(r.w/3)});
    const float val_width=std::min(std::max(float(px(62)),measure(value)+px(10)),r.w-2*side);
    const bool named=!label.empty() && r.w-2*side-val_width>px(43);
    auto left=nk_rect(named?r.x+r.w-2*side-val_width:r.x,r.y,side,r.h);
    auto right=nk_rect(r.x+r.w-side,r.y,side,r.h);
    if (visible(r)) {
        fill(r,corner(),colors.panel);
        if (named) type(nk_rect(r.x+px(12),r.y,left.x-r.x-px(15),r.h),label,colors.text,-1);
        type(nk_rect(left.x+side,r.y,right.x-left.x-side,r.h),value,colors.text,0);
    }
    auto key = [&](Rect k,const char* icon,bool enabled) {
        const auto h=hit(k,id);
        if (visible(k)) {
            auto inner=inset(k,px(5),px(6));
            if (inner.w>0 && inner.h>0) {
                fill(inner,std::min(corner(),px(9)),h.down&&enabled?colors.accent:colors.raised);
                glyph(icon,k.x+k.w/2,k.y+k.h/2,std::min(px(23),side/2),
                      !enabled?colors.muted:h.down?colors.ink:colors.highlight);
            }
        }
        if (!enabled) return false;
        if (h.down && touch.hold) { repeat_id=serial; repeat_at=touch.duration; }
        if (h.down && serial==repeat_id && touch.duration>=repeat_at) {
            repeat_at=touch.duration+(touch.duration>1.8f?.065f:.15f);
            return true;
        }
        return h.clicked && repeat_id!=serial;
    };
    bool dec=key(left,"minus",can_dec);
    bool inc=key(right,"plus",can_inc);
    return int(inc)-int(dec);
}

int TouchPanel::swatches(const std::vector<int>& shades,int index,const std::string& id) {
    int n=int(shades.size());
    if (!n || n>12 || index<0 || index>=n)
        throw std::invalid_argument("[GUI] Color selection out of range");
    auto r=next(50);
    int d=std::min({int(r.w/n)-px(6),int(r.h)-px(8),px(39)});
    if (d<8) throw std::invalid_argument("[GUI] Not enough space for the palette");
    const auto h=hit(r,id);
    auto idx=[&](float x) { return std::clamp(int((x-r.x)*n/r.w),0,n-1); };
    if (h.clicked && idx(touch.x0)==idx(touch.x)) index=idx(touch.x);
    if (visible(r)) fill(r,corner(),colors.panel);
    for (int i=0;i<n;++i) {
        auto box=nk_rect(r.x+i*r.w/n,r.y,r.w/n,r.h);
        if (!visible(box)) continue;
        const int rgb=shades[i];
        if (rgb<0 || rgb>0xffffff) throw std::invalid_argument("[GUI] Invalid palette color");
        const auto fg=nk_rgb(rgb>>16,(rgb>>8)&255,rgb&255);
        float x=box.x+box.w/2, y=box.y+box.h/2;
        auto dot=nk_rect(x-d/2,y-d/2,d,d);
        nk_fill_circle(canvas,dot,fg);
        nk_stroke_circle(canvas,dot,1,mix(fg,colors.text,56));
        if (i==index || (h.down && idx(touch.x)==i)) {
            nk_stroke_circle(canvas,nk_rect(dot.x-2,dot.y-2,d+4,d+4),2,colors.text);
            if (i==index)
                glyph("check",x,y,int(d*.67f),fg.r*299+fg.g*587+fg.b*114>145000?
                      nk_rgb(6,13,26):nk_rgb(255,255,255));
        }
    }
    return index;
}

int TouchPanel::nav(const std::vector<std::string>& labels,const std::vector<std::string>& icons,
                    int selected,const std::string& id) {
    check();
    int n=int(labels.size());
    if (nav_drawn || fixed_next || pinned || row_h || cols!=1 || cursor!=body.y+(body.y?gap:gap*2))
        throw std::logic_error("[GUI] Put nav first in the frame");
    if (n<2 || n>6 || selected<0 || selected>=n || (!icons.empty() && icons.size()!=labels.size()))
        throw std::invalid_argument("[GUI] Expected 2..6 navigation items with matching icons");
    nav_drawn=true;
    const int height=std::min(int(body.h*.46f),px(icons.empty()?43:55));
    if (height<14 || screen.w/n<16)
        throw std::invalid_argument("[GUI] Page too small for navigation");
    body.h-=height;
    auto bar=nk_rect(0,body.y+body.h,screen.w,height);
    scissor(screen);
    fill(bar,0,colors.panel);
    fill(nk_rect(bar.x,bar.y,bar.w,1),0,colors.edge);
    // Capture once, before painting, so a tap never highlights two items.
    auto h=hit(bar,id);
    auto idx=[&](float x) { return std::clamp(int(x*n/screen.w),0,n-1); };
    if (h.clicked && idx(touch.x0)==idx(touch.x)) selected=idx(touch.x);
    for (int i=0;i<n;++i) {
        auto b=nk_rect(i*screen.w/n,bar.y,screen.w/n,bar.h);
        auto c=selected==i?colors.highlight:colors.muted;
        if (h.down && idx(touch.x)==i) fill(inset(b,px(2),px(2)),corner(),colors.raised);
        if (selected==i) fill(nk_rect(b.x+b.w*.27f,b.y,b.w*.46f,px(3)),px(2),c);
        if (!icons.empty() && !icons[i].empty() && b.h>px(35)) {
            glyph(icons[i],b.x+b.w*.5f,b.y+b.h*.36f,px(22),c);
            b.y+=b.h*.54f; b.h*=.43f;
        }
        type(inset(b,px(3),0),labels[i],c,0,1);
    }
    if (h.clicked) { scroll=0; max_scroll=0; }
    scissor(body);
    return selected;
}

std::pair<float,float> TouchPanel::joystick(float deadzone,const std::string& id) {
    if (!(deadzone>=0 && deadzone<1)) throw std::invalid_argument("[GUI] Invalid joystick deadzone");
    auto r=next(162);
    auto h=hit(r,id,true);
    const float cx=r.x+r.w*.5f,cy=r.y+r.h*.5f;
    const int radius=int(std::min(r.w,r.h)/2)-px(10);
    if (radius<px(15)) throw std::invalid_argument("[GUI] Joystick needs more space");
    const int handle=std::max(px(9),int(radius*.285f));
    float x=0,y=0;
    const bool active=capture==id && capture_index==serial && touch.down && !touch.cancelled;
    if (active && touch.pressed) {
        pad_held=std::hypot(touch.x-cx,touch.y-cy)<=radius+px(6);
        if (!pad_held) capture.clear();
    }
    if (active && pad_held) {
        captured_slider=true;
        x=(touch.x-cx)/(radius-handle); y=(cy-touch.y)/(radius-handle);
        const float len=std::hypot(x,y);
        const float gain=len<=deadzone?0:std::min(1.f,(len-deadzone)/(1-deadzone))/len;
        x*=gain; y*=gain;
    }
    if (!visible(r)) return {};
    fill(r,corner(),colors.panel);
    auto circle = [&](float px,float py,int size,nk_color color) {
        nk_fill_circle(canvas,nk_rect(px-size,py-size,size*2,size*2),color);
    };
    circle(cx,cy,radius,colors.raised);
    nk_stroke_line(canvas,cx-radius,cy,cx+radius,cy,1,colors.edge);
    nk_stroke_line(canvas,cx,cy-radius,cx,cy+radius,1,colors.edge);
    nk_stroke_circle(canvas,nk_rect(cx-radius/2,cy-radius/2,radius,radius),1,colors.edge);
    const float dx=cx+x*(radius-handle),dy=cy-y*(radius-handle);
    if (active && pad_held) {
        nk_stroke_line(canvas,cx,cy,dx,dy,px(3),colors.accent);
        circle(dx,dy,handle+px(4),translucent(colors.accent,60));
    }
    circle(dx,dy,handle,(active && pad_held)||h.down?colors.accent:colors.muted);
    circle(dx,dy,std::max(2,handle/4),colors.panel);
    return {x,y};
}

std::pair<int,float> TouchPanel::picker(const std::string& title,const std::vector<std::string>& options,
                                      int selected,float offset) {
    check();
    const int n=int(options.size());
    if (n<1 || n>256 || selected<0 || selected>=n || !std::isfinite(offset))
        throw std::invalid_argument("[GUI] Expected 1..256 choices");
    modal=true;
    scissor(screen);
    fill(screen,0,colors.bg);
    int header=std::min(int(screen.h*.34f),px(47)),line=std::max(1,px(48));
    auto exit=nk_rect(screen.w-header,0,header,header);
    const auto& p=key_touch;
    auto inside=[&](Rect rect) { return within(rect,p.x0,p.y0) && within(rect,p.x,p.y); };
    if (p.down && inside(exit)) fill(inset(exit,px(3),px(3)),corner(),colors.raised);
    glyph("close",exit.x+header/2,header/2,std::min(px(20),header),colors.muted);
    type(nk_rect(margin,0,exit.x-margin,header),title,colors.text,-1);
    int choice=(p.tap && inside(exit))?-2:-1;
    auto list=nk_rect(0,header,screen.w,screen.h-header);
    scissor(list);
    const float limit=std::max(0.f,n*line-list.h);
    if (offset<0) offset=(selected+.5f)*line-list.h/2;
    if (within(list,p.x0,p.y0)) offset-=p.dy;
    offset=std::clamp(offset,0.f,limit);
    for (int i=int(offset/line);i<n;++i) {
        float y=header+i*line-std::round(offset);
        if (y>=screen.h) break;
        auto row=nk_rect(margin,y,screen.w-2*margin,line-std::min(gap,line/4));
        const bool down=inside(row) && inside(list);
        if (p.tap && down) choice=i;
        const bool on=i==selected;
        fill(row,corner(),p.down && down?colors.raised:on?mix(colors.panel,colors.accent,34):colors.panel);
        type(nk_rect(row.x+px(12),y,row.w-px(53),row.h),options[i],on?colors.highlight:colors.text,-1);
        if (on) glyph("check",row.x+row.w-px(22),row.y+row.h/2,px(21),colors.highlight);
    }
    if (limit>0) {
        float thumb=std::min(list.h,std::max(10.f,list.h*list.h/(list.h+limit)));
        fill(nk_rect(list.w-4,header+std::round(offset*(list.h-thumb)/limit),3,thumb),2,colors.muted);
    }
    scissor(screen);
    return {choice,offset};
}

int TouchPanel::confirm(const std::string& title,const std::string& message,const std::string& accept,
                        const std::string& cancel,bool danger) {
    check();
    modal=true;
    scissor(screen);
    fill(screen,0,nk_rgba(0,6,18,166));
    const int w=std::min(int(screen.w)-px(16),px(354));
    const int h=std::min(int(screen.h)-px(12),px(172));
    if (w<80 || h<68) throw std::invalid_argument("[GUI] Screen too small for a dialog");
    const auto fg=danger?colors.danger:colors.accent;
    auto box=nk_rect((screen.w-w)/2,(screen.h-h)/2,w,h);
    fill(box,corner(),colors.panel);
    auto b=inset(box,px(10),px(10));
    const int footer=std::min(int(b.h*.38f),px(46));
    const float head=std::min(float(px(38)),(b.h-footer)*.42f);
    int side=std::min(int(head),px(32));
    if (b.w>px(140)) icon_box(nk_rect(b.x,b.y,side,side),danger?"warning":"check",fg);
    else side=0;
    type(nk_rect(b.x+side+px(6),b.y,b.w-side-px(7),head),title,colors.text,-1);
    auto note=nk_rect(b.x+px(3),b.y+head,b.w-px(6),b.h-head-footer-px(3));
    size_t cut=message.find('\n'), skip=1;
    const auto small=UiFont::variant(font,1);
    if (cut==std::string::npos && note.h>=2*small->height && measure(message,1)>note.w) {
        // Fit a second line without splitting multibyte characters.
        cut=skip=0;
        float width=0;
        while (cut<message.size()) {
            nk_rune rune;
            const auto p=message.data()+cut;
            const int bytes=nk_utf_decode(p,&rune,int(message.size()-cut));
            if (bytes<=0) break;
            width+=small->width(small->userdata,small->height,p,bytes);
            if (width>note.w) break;
            cut+=bytes;
        }
    }
    if (cut!=std::string::npos) {
        note.h*=.5f;
        type(note,message.substr(0,cut),colors.muted,-1,1);
        note.y+=note.h;
        type(note,message.substr(cut+skip),colors.muted,-1,1);
    } else type(note,message,colors.muted,-1,1);
    auto key=[&](bool primary,const std::string& label) {
        const float width=(b.w-px(8))*.5f;
        auto r=nk_rect(primary?b.x+b.w-width:b.x,b.y+b.h-footer,width,footer);
        const bool inside=within(r,key_touch.x,key_touch.y) && within(r,key_touch.x0,key_touch.y0);
        auto bg=primary?fg:colors.raised;
        fill(r,corner(),inside && key_touch.down?mix(bg,colors.bg,55):bg);
        const auto ink=bg.r*299+bg.g*587+bg.b*114>145000?nk_rgb(7,15,26):nk_rgb(255,255,255);
        type(inset(r,px(4),0),label,primary?ink:colors.text,0);
        return inside && key_touch.tap;
    };
    const bool no=key(false,cancel);
    const bool yes=key(true,accept);
    return yes?1:no?-1:0;
}
} // namespace visiong::gui
