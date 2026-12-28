// SPDX-License-Identifier: LGPL-3.0-or-later
#include "modules/internal/gui_touch_panel.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace visiong::gui {
namespace {
using Box = struct nk_rect;
Box intersect(Box a,Box b) {
    const float l=std::max(a.x,b.x), t=std::max(a.y,b.y);
    return nk_rect(l,t,std::max(0.f,std::min(a.x+a.w,b.x+b.w)-l),
                       std::max(0.f,std::min(a.y+a.h,b.y+b.h)-t));
}
void choices(const std::vector<std::string>& values,int selected,size_t limit) {
    if (values.empty() || values.size()>limit || selected<0 || size_t(selected)>=values.size())
        throw std::invalid_argument("[GUI] Invalid option count or selection");
}
} // namespace

bool TouchPanel::checkbox(const std::string& label,bool value,const std::string& id) {
    auto r=next(46);
    const int size=std::min({px(23),int(r.h)-6,int(r.w)-6});
    if (size<10) throw std::invalid_argument("[GUI] Checkbox needs more space");
    const auto h=hit(r,id);
    if (h.clicked) value=!value;
    if (!visible(r)) return value;
    fill(r,corner(),h.down?colors.raised:colors.panel);
    const int pad=std::min(px(12),int(r.w-size)/2);
    auto tick=nk_rect(r.x+pad,r.y+int((r.h-size)*.5f),size,size);
    fill(tick,px(6),value?colors.accent:colors.bg);
    if (value) glyph("check",tick.x+size*.5f,tick.y+size*.5f,int(size*.78f),colors.ink);
    else outline(tick,px(6),colors.muted);
    type(nk_rect(tick.x+size+pad,r.y,r.w-size-3*pad,r.h),label,colors.text,-1);
    return value;
}

bool TouchPanel::collapse(const std::string& label,bool expanded,const std::string& id) {
    auto r=next(46);
    const int pad=px(12);
    if (r.w<px(42) || r.h<px(16)) throw std::invalid_argument("[GUI] Section needs more space");
    const auto h=hit(r,id);
    if (h.clicked) expanded=!expanded;
    if (!visible(r)) return expanded;
    fill(r,corner(),h.down?colors.raised:colors.panel);
    const auto fg=expanded?colors.highlight:colors.muted;
    const int x=int(r.x+r.w)-2*pad,y=int(r.y+r.h*.5f),d=px(5);
    if (expanded) {
        nk_stroke_line(canvas,x-d,y-d/2,x,y+d/2,px(2),fg);
        nk_stroke_line(canvas,x,y+d/2,x+d,y-d/2,px(2),fg);
    } else glyph("next",x,y,px(20),fg);
    type(nk_rect(r.x+pad,r.y,r.w-4*pad,r.h),label,expanded?fg:colors.text,-1);
    return expanded;
}

int TouchPanel::radio(const std::vector<std::string>& labels,int selected,const std::string& id) {
    choices(labels,selected,16);
    int count=int(labels.size());
    const auto r=next(42*count);
    if (r.w<px(34) || r.h<16*count)
        throw std::invalid_argument("[GUI] Radio group needs more space");
    // One gesture target for the entire group, stable even as rows scroll out.
    const auto h=hit(r,id);
    auto index=[&](float y){
        return std::clamp(((int(y-r.y)+1)*count-1)/int(r.h),0,count-1);
    };
    if (h.clicked && index(touch.y0)==index(touch.y)) selected=index(touch.y);
    if (!visible(r)) return selected;
    fill(r,corner(),colors.panel);
    const int side=std::min({px(20),int(r.h/count)-6,int(r.w)/2});
    const int pad=std::min(px(12),int(r.w-side)/2);
    for (int i=0;i<count;++i) {
        const int y=int(r.h)*i/count, end=int(r.h)*(i+1)/count;
        const auto line=nk_rect(r.x,r.y+y,r.w,end-y);
        if (!visible(line)) continue;
        const int cx=int(r.x)+pad+side/2,cy=int(line.y)+int(line.h/2);
        const auto fg=selected==i?colors.highlight:colors.muted;
        if (h.down && index(touch.y)==i) fill(line,corner(),colors.raised);
        if (i) fill(nk_rect(line.x+2*pad+side,line.y,line.w-3*pad-side,1),0,colors.raised);
        nk_stroke_circle(canvas,nk_rect(cx-side/2,cy-side/2,side,side),px(2),fg);
        if (selected==i) {
            const int d=std::max(2,side/4);
            nk_fill_circle(canvas,nk_rect(cx-d,cy-d,2*d,2*d),fg);
        }
        type(nk_rect(line.x+2*pad+side,line.y,line.w-3*pad-side,line.h),
             labels[i],selected==i?fg:colors.text,-1);
    }
    return selected;
}

int TouchPanel::wheel(const std::vector<std::string>& labels,int selected,const std::string& id) {
    choices(labels,selected,256);
    auto r=next(114);
    if (r.w<px(36) || r.h<54) throw std::invalid_argument("[GUI] Wheel needs more space");
    const int pitch=int(r.h)/3, mid=int(r.y+r.h*.5f);
    const auto h=hit(r,id,true);
    const bool own=capture==id && capture_index==serial && !touch.cancelled;
    if (own && touch.pressed) {
        pad_held=captured_slider=true;
        wheel_origin=selected;
    }
    const int last=int(labels.size())-1;
    if (own && (touch.down || touch.ended)) {
        const int delta=h.clicked?(touch.y<mid-pitch/2?-1:touch.y>=mid+pitch/2?1:0)
                                  :int(std::round((touch.y0-touch.y)/pitch));
        selected=std::clamp(wheel_origin+delta,0,last);
    }
    if (!visible(r)) return selected;
    fill(r,corner(),colors.panel);
    const int pad=std::min(px(6),pitch/4);
    fill(nk_rect(r.x+pad,mid-pitch/2,r.w-2*pad,pitch),corner(),colors.raised);
    for (int k=-1;k<=1;++k) {
        int i=selected+k;
        if (i<0 || i>last) continue;
        auto row=nk_rect(r.x+2*pad,mid-pitch/2+k*pitch,r.w-4*pad,pitch);
        type(row,labels[i],k?colors.muted:colors.highlight,0,k?1:0);
    }
    return selected;
}

std::pair<int,int> TouchPanel::dpad(const std::string& id) {
    auto r=next(156);
    const int cell=int(std::min(r.w,r.h))/3;
    if (cell<18) throw std::invalid_argument("[GUI] Direction pad needs more space");
    const int cx=int(r.x+r.w*.5f), cy=int(r.y+r.h*.5f);
    auto pad=nk_rect(cx-3*cell/2,cy-3*cell/2,3*cell,3*cell);
    hit(pad,id,true);
    const bool active=capture==id && capture_index==serial && touch.down && !touch.cancelled;
    if (active && touch.pressed) pad_held=captured_slider=true;
    if (!visible(r)) return {};
    int dx=0,dy=0;
    if (active && pad_held && within(pad,touch.x,touch.y) && within(clip,touch.x,touch.y)) {
        const float x=touch.x-cx,y=cy-touch.y;
        if (std::abs(x)>std::abs(y) && std::abs(x)>cell*.45f) dx=x>0?1:-1;
        else if (std::abs(y)>cell*.45f) dy=y>0?1:-1;
    }
    const int half=cell/2-std::min(px(3),cell/7),d=std::max(3,cell/7);
    const auto dot=active&&!dx&&!dy?colors.accent:colors.edge;
    nk_fill_circle(canvas,nk_rect(cx-d,cy-d,2*d,2*d),dot);
    for (auto [x,y]: {std::pair<int,int>{-1,0},{1,0},{0,-1},{0,1}}) {
        const int u=cx+x*cell,v=cy-y*cell;
        const bool down=x==dx && y==dy;
        const auto fg=down?colors.ink:colors.highlight;
        fill(nk_rect(u-half,v-half,2*half,2*half),corner(),down?colors.accent:colors.raised);
        const int tx=u+x*d/2,ty=v-y*d/2;
        for (int side : {-1,1})
            nk_stroke_line(canvas,tx,ty,tx-x*d+side*y*d,ty+y*d+side*x*d,std::max(2,px(2)),fg);
    }
    return {dx,dy};
}

void TouchPanel::paragraph(const std::string& value,int max_lines,const std::string& align,bool muted) {
    if (max_lines<1 || max_lines>64 || value.size()>16384 ||
        (align!="left" && align!="right" && align!="center"))
        throw std::invalid_argument("[GUI] Text expects 1..64 lines, up to 16 KiB and left/center/right alignment");
    const bool autosize=!fixed_next && cols==1 && !row_h;
    auto r=next(26);
    const int pitch=std::max(int(std::ceil(font->height))+px(4),px(24));
    const int direction=align=="left"?-1:align=="right"?1:0;
    const int limit=autosize?max_lines:std::min(max_lines,std::max(1,int(r.h)/pitch));
    const int length=int(value.size());
    int pos=0, lines=0;
    const auto prev=clip;
    if (!autosize) {
        if (!visible(r)) return;
        scissor(intersect(prev,r));
    }
    // Decode once, at most one unfinished word of lookahead. Never cut a
    // multibyte glyph, even on a very narrow display or a forced line break.
    do {
        const int begin=pos;
        int last_space=-1, end=begin;
        float width=0;
        bool newline=false;
        while (pos<length) {
            const char c=value[pos];
            if (c=='\n'||c=='\r') {
                ++pos;
                if (c=='\r' && pos<length && value[pos]=='\n') ++pos;
                newline=true;
                break;
            }
            nk_rune rune;
            const int n=nk_utf_decode(value.data()+pos,&rune,length-pos);
            if (n<=0) throw std::invalid_argument("[GUI] Invalid UTF-8");
            width+=font->width(font->userdata,font->height,value.data()+pos,n);
            if (c==' ' || c=='\t') last_space=pos;
            if (width>r.w && pos>begin) {
                if (last_space>begin) {
                    end=last_space;
                    pos=last_space+1;
                }
                while (pos<length && (value[pos]==' ' || value[pos]=='\t')) ++pos;
                break;
            }
            pos+=n;
            end=pos;
        }
        const auto box=nk_rect(r.x,r.y+pitch*lines,r.w,autosize?pitch:std::min(pitch,int(r.h)));
        if (visible(box)) {
            auto line=value.substr(begin,end-begin);
            if (lines+1==limit && pos<length) line+="…";
            type(box,line,muted?colors.muted:colors.text,direction);
        }
        ++lines;
        if (pos==length && !newline) break;
    } while (lines<limit);
    if (autosize) cursor+=lines*pitch-int(r.h);
    else scissor(prev);
}

void TouchPanel::log(const std::vector<std::string>& lines,int rows) {
    if (rows<1 || rows>32 || lines.size()>size_t(rows))
        throw std::invalid_argument("[GUI] Log expects up to 32 rows");
    auto r=next(22*rows+16);
    if (!visible(r)) return;
    const int pad=std::min({px(8),int(r.h)/5,int(r.w)/6});
    const int step=(int(r.h)-2*pad)/rows;
    if (step<10 || r.w<14) throw std::invalid_argument("[GUI] Log needs more space");
    fill(r,corner(),colors.panel);
    const auto prev=clip;
    scissor(intersect(prev,r));
    int y=int(r.y)+pad;
    for (size_t i=0;i<lines.size();++i,y+=step) {
        const bool current=i+1==lines.size();
        if (current) fill(nk_rect(r.x+pad,y+2,px(3),step-4),1,colors.accent);
        type(nk_rect(r.x+2*pad,y,r.w-3*pad,step),lines[i],current?colors.text:colors.muted,-1,1);
    }
    scissor(prev);
}

void TouchPanel::spinner(const std::string& label,int phase,const std::string& name) {
    if (phase<0 || phase>=12) throw std::invalid_argument("[GUI] Expected phase 0..11");
    const auto color=tone(name);
    auto r=next(44);
    if (!visible(r)) return;
    const int radius=std::min({px(12),int(r.h)/3,int(r.w)/3});
    if (radius<4) throw std::invalid_argument("[GUI] Spinner needs more space");
    const int dot=std::max(1,radius/5);
    const int cx=int(r.x)+(label.empty()?int(r.w)/2:2*radius),cy=int(r.y+r.h*.5f);
    constexpr int offsets[]={0,50,87,100,87,50,0,-50,-87,-100,-87,-50};
    for (int i=0;i<12;++i) {
        const int x=cx+radius*offsets[i]/100,y=cy-radius*offsets[(i+3)%12]/100;
        auto c=color;
        c.a=nk_byte(255-19*((phase+12-i)%12));
        nk_fill_circle(canvas,nk_rect(x-dot,y-dot,2*dot,2*dot),c);
    }
    type(nk_rect(cx+2*radius,r.y,r.w-4*radius,r.h),label,colors.text,-1);
}

} // namespace visiong::gui
