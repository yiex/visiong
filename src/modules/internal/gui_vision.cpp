// SPDX-License-Identifier: LGPL-3.0-or-later
#include "modules/internal/gui_touch_panel.h"
#include "visiong/core/ImageBuffer.h"
#include "visiong/core/BufferStateMachine.h"
#include "visiong/common/pixel_format.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace visiong::gui {
namespace {
using Box = struct nk_rect;
Box overlap(Box a, Box b) {
    float x=std::max(a.x,b.x), y=std::max(a.y,b.y);
    return nk_rect(x,y,std::max(0.f,std::min(a.x+a.w,b.x+b.w)-x),
                       std::max(0.f,std::min(a.y+a.h,b.y+b.h)-y));
}
int scaled(int size, int mul, int div) {
    return std::max(1,(size*mul+div/2)/div);
}
// Accumulate distinct lanes independently. A flat frame should not build a
// read-after-write chain on one counter for every pixel. Reduce to the
// requested bin count only once per frame, retaining an exact mean.
struct Levels {
    alignas(8) unsigned cells[4][256]{};

    void line(const uint8_t* src,int width,int channels,int red,int offset,int stride) {
        int x=0;
#if defined(__ARM_NEON)
        if (stride==1) {
            // Keep the converted samples in L1. There is no intermediate frame.
            alignas(8) uint8_t block[128];
            const auto wr=vdup_n_u8(77),wg=vdup_n_u8(150),wb=vdup_n_u8(29);
            for (;x+8<=width;) {
                const int n=std::min(128,(width-x)&~7);
                for (int k=0;k<n;k+=8) {
                    const uint8_t* p=src+(x+k)*channels;
                    uint8x8_t value;
                    if (channels==1) value=vld1_u8(p);
                    else {
                        uint8x8x3_t rgb;
                        if (channels==4) {
                            const auto rgba=vld4_u8(p);
                            rgb.val[0]=rgba.val[0];
                            rgb.val[1]=rgba.val[1];
                            rgb.val[2]=rgba.val[2];
                        } else rgb=vld3_u8(p);
                        if (offset>=0) value=rgb.val[offset];
                        else {
                            auto y=vmull_u8(rgb.val[red],wr);
                            y=vmlal_u8(y,rgb.val[1],wg);
                            y=vmlal_u8(y,rgb.val[2-red],wb);
                            value=vrshrn_n_u16(y,8);
                        }
                    }
                    vst1_u8(block+k,value);
                }
                for (int i=0;i<n;i+=4) {
                    ++cells[0][block[i]];
                    ++cells[1][block[i+1]];
                    ++cells[2][block[i+2]];
                    ++cells[3][block[i+3]];
                }
                x+=n;
            }
        }
#endif
        for (;x<width;x+=stride) {
            const auto* p=src+x*channels;
            const int v=offset>=0?p[offset]:(77*p[red]+150*p[1]+29*p[2-red]+128)>>8;
            ++cells[0][v];
        }
    }
};
render::Sprite packed(const ImageBuffer& src) {
    if (!src.is_valid() || src.width<=0 || src.height<=0 || src.width>16384 || src.height>16384 ||
        src.w_stride<src.width || src.w_stride>65536)
        throw std::invalid_argument("[GUI] Expected a valid packed image");
    const bool gray=src.format==visiong::kGray8Format;
    if (!gray && src.format!=RK_FMT_BGR888 && src.format!=RK_FMT_RGB888 && src.format!=RK_FMT_RGBA8888)
        throw std::invalid_argument("[GUI] Use a BGR, RGB, RGBA or grayscale input image");
    render::Sprite s;
    s.channels=gray?1:(src.format==RK_FMT_RGBA8888?4:3);
    s.pitch=src.w_stride*s.channels;
    s.red=src.format==RK_FMT_BGR888?2:0;
    if (uint64_t(s.pitch)*(src.height-1)+uint64_t(src.width)*s.channels>src.get_size())
        throw std::invalid_argument("[GUI] Image storage is too small");
    return s;
}
} // namespace

TouchPanel::Window TouchPanel::window(int count,int nrows,int columns,int h,const std::string& id) {
    check();
    if (fixed_next || col || cols!=1 || row_h)
        throw std::logic_error("[GUI] Set height directly on a full-row list or gallery");
    if (h<12 || h>16384 || count<0 || nrows<0 || count>std::numeric_limits<int>::max()-serial)
        throw std::invalid_argument("[GUI] Invalid collection size or row height");
    // Integral scroll coordinates must fit in a float mantissa.
    const int pitch=h+gap;
    if (cursor>0xffffff || nrows>(0xffffff-cursor)/pitch)
        throw std::invalid_argument("[GUI] Collection exceeds the page's scroll range");
    long_press=false;
    if (pinned) { scissor(body); pinned=false; }
    const int start=cursor, end=start+pitch*nrows;
    // A shrinking full-page data source may move the last row above the
    // current viewport. Clamp before asking it for rows, not a frame later.
    if (start==int(body.y)+(body.y?gap:gap*2)) {
        if (single_view==id) scroll=std::min(scroll,float(std::max(0,end-int(body.y+body.h))));
        single_view=id;
        view_end=end;
    }
    const int origin=start-int(std::round(scroll));
    const int first=std::clamp((int(body.y)-origin+gap)/pitch,0,nrows);
    const int stop=std::clamp((int(body.y+body.h)-origin+pitch-1)/pitch,first,nrows);
    const int base=serial;
    cursor=start+pitch*first;
    serial=base+std::min(count,first*columns);
    return {stop,first,end,base};
}

int TouchPanel::list(int count,const TouchRowProvider& fetch,const std::string& icon,int height,
                     const std::string& id) {
    if (!fetch) throw std::invalid_argument("[GUI] Missing row provider");
    const int h=height?height:px(49);
    const auto view=window(count,count,1,h,id);
    int clicked=-1;
    for (int i=view.first; i<view.stop; ++i) {
        const auto r=fetch(i);
        row_h=h;
        // Changing a row title between press and lift invalidates its tap.
        if (item(r.label,r.detail,r.icon.empty()?icon:r.icon,"accent",true,
                 id+"/"+std::to_string(i)+"/"+r.label)) clicked=i;
    }
    cursor=view.end;
    serial=view.base+count;
    return clicked;
}

int TouchPanel::gallery(int count,const TouchImageProvider& fetch,int n,int height,
                        const std::string& fit,const std::string& id) {
    check();
    if (!fetch || n<1 || n>12 || count<0 || (fit!="contain" && fit!="cover" && fit!="stretch"))
        throw std::invalid_argument("[GUI] Expected images, 1..12 columns and a valid fit");
    if ((int(screen.w)-2*margin-2*gap*(n-1))<n*12)
        throw std::invalid_argument("[GUI] Too many columns for gallery width");
    const int h=height?height:px(80);
    const int nrows=count/n+(count%n!=0);
    const auto view=window(count,nrows,n,h,id);
    const auto key=id+"/"+std::to_string(count)+"/"+std::to_string(n)+"/";
    int selected=-1;
    for (int j=view.first;j<view.stop;++j) {
        row(n,h);
        for (int i=j*n;i<std::min(count,(j+1)*n);++i) {
            const auto tap=image(fetch(i),fit,"point",1,key+std::to_string(i));
            if (tap[2]) selected=i;
        }
    }
    if (col) row(1,0);  // partial last row
    cursor=view.end;
    serial=view.base+count;
    return selected;
}

std::pair<double,double> TouchPanel::range_slider(const std::string& label,double first,double last,
        double low,double high,double step,const std::string& id) {
    const double span=high-low;
    if (!std::isfinite(low) || !std::isfinite(high) || !std::isfinite(step) ||
        !std::isfinite(first) || !std::isfinite(last) || !(step>0) || !(span>0) ||
        !std::isfinite(span) || span/step>1e9 || first<low || last>high || first>last)
        throw std::invalid_argument("[GUI] Expected finite ordered range and positive step");
    const auto r=next(60);
    if (r.w<44 || r.h<24) throw std::invalid_argument("[GUI] Range slider needs more space");
    auto h=hit(r,id,true);
    if (!visible(r)) return {first,last};
    const bool caption=r.h>=font->height+px(26);
    const int radius=std::max(5,std::min({px(10),int(r.h/2)-2,int(r.w/8)}));
    const int x0=int(r.x)+radius+5, x1=int(r.x+r.w)-radius-5;
    const int cy=caption?int(r.y+r.h)-radius-px(6):int(r.y+r.h/2);
    auto x_at=[&](double v) {return x0+int(std::round((v-low)/span*(x1-x0)));};
    const int a=x_at(first), b=x_at(last);
    if (h.down && touch.pressed) {
        const float da=std::abs(touch.x0-a), db=std::abs(touch.x0-b);
        range_handle=da<db?-1:db<da?1:0;
        range_anchor=std::min(da,db)<=radius+3 ? touch.x0-(range_handle==1?b:a) : 0;
    }
    if (h.clicked || h.dragging) {
        if (!range_handle) {
            range_handle=touch.x<touch.x0?-1:touch.x>touch.x0?1:touch.x<(a+b)*.5f?-1:1;
            if (a!=b) range_anchor=0;
        }
        const double ratio=std::clamp((touch.x-(h.clicked?0:range_anchor)-x0)/double(x1-x0),0.,1.);
        const double value=ratio<=0?low:ratio>=1?high:
                           std::clamp(low+std::round(ratio*span/step)*step,low,high);
        if (range_handle<0) first=std::min(last,value);
        else last=std::max(first,value);
    }
    fill(r,corner(),h.dragging?colors.raised:colors.panel);
    if (caption) {
        char s[64];
        std::snprintf(s,sizeof(s),"%.7g  –  %.7g",double(first),double(last));
        float w=std::min(r.w-4,measure(s,1)+px(5));
        const float pad=std::min(float(px(10)),.1f*r.w);
        type(nk_rect(r.x+pad,r.y+1,r.w-2*pad-w,cy-radius-r.y-1),label,colors.text,-1,1);
        type(nk_rect(r.x+r.w-pad-w,r.y+1,w,cy-radius-r.y-1),s,colors.highlight,1,1);
    }
    const int p=x_at(first), q=x_at(last);
    const int bar=std::max(2,px(2));
    fill(nk_rect(x0,cy-bar,x1-x0,bar*2),bar,colors.edge);
    if (q>p) fill(nk_rect(p,cy-bar,q-p,bar*2),bar,colors.accent);
    auto knob=[&](int x,int side) {
        const bool active=(h.down||h.dragging) && side==range_handle;
        nk_fill_circle(canvas,nk_rect(x-radius,cy-radius,2*radius,2*radius),colors.accent);
        int d=std::max(2,radius-px(3));
        nk_fill_circle(canvas,nk_rect(x-d,cy-d,2*d,2*d),active?colors.ink:nk_rgb(248,252,255));
    };
    knob(p,-1);knob(q,1);
    return {first,last};
}

TouchRegion TouchPanel::select_region(Rect area,bool box,int min_size,const std::string& id,
                                      TouchRegion source_map) {
    if (min_size<1 || min_size>16384)
        throw std::invalid_argument("[GUI] min_size must be 1..16384");
    const Rect v=overlap(area,clip);
    const auto h=hit(v,id,box);
    if (touch.pressed && h.down) {
        selection_bounds=area;
        selection_map=source_map;
        selecting=box;
        if (box) captured_slider=true;
    }
    const bool owned=capture==id && capture_index==serial && !touch.cancelled;
    if (!owned || v.w<1 || v.h<1) return {};
    if (source_map!=selection_map || area.x!=selection_bounds.x || area.y!=selection_bounds.y ||
        area.w!=selection_bounds.w || area.h!=selection_bounds.h) {
        capture.clear();
        selecting=false;
        return {};
    }
    auto clamp_x=[&](float x) { return int(std::clamp(x,v.x,v.x+v.w-1)); };
    auto clamp_y=[&](float y) { return int(std::clamp(y,v.y,v.y+v.h-1)); };
    const int x=clamp_x(touch.x), y=clamp_y(touch.y);
    const int a=clamp_x(touch.x0), b=clamp_y(touch.y0);
    const int left=std::min(a,x), top=std::min(b,y);
    const int w=std::abs(x-a)+1, height=std::abs(y-b)+1;
    if (!box && h.clicked) return {x,y,1,1};
    if (box && selecting && touch.ended && w>=min_size && height>=min_size)
        return {left,top,w,height};
    if (!touch.down || !(box?selecting:h.down)) return {};
    const auto prev=clip;
    scissor(v);
    const auto edge=nk_rgba(2,9,15,232);
    const int d=std::max(5,px(10));
    if (box && w>2 && height>2) {
        fill(nk_rect(left,top,w,height),0,nk_rgba(colors.accent.r,colors.accent.g,colors.accent.b,32));
        outline(nk_rect(left-1,top-1,w+2,height+2),0,edge);
        outline(nk_rect(left,top,w,height),0,colors.accent);
        for (int cx : {left,left+w-1})
            for (int cy : {top,top+height-1})
                fill(nk_rect(cx-3,cy-3,7,7),2,colors.accent);
    } else {
        nk_stroke_line(canvas,x-d,y,x+d,y,3,edge);
        nk_stroke_line(canvas,x,y-d,x,y+d,3,edge);
        nk_stroke_line(canvas,x-d,y,x+d,y,1,colors.accent);
        nk_stroke_line(canvas,x,y-d,x,y+d,1,colors.accent);
        nk_stroke_circle(canvas,nk_rect(x-5,y-5,10,10),1,colors.accent);
    }
    scissor(prev);
    return {};
}

TouchRegion TouchPanel::pick(bool box,int min_size,const std::string& id) {
    check();
    long_press=false;
    // By default the sensor plane sits underneath the controls; it must
    // neither consume a layout row nor take over the title or navigation.
    if (fixed_next) return select_region(next(1),box,min_size,id);
    if (pinned) { scissor(body);pinned=false; }
    return select_region(body,box,min_size,id);
}

TouchRegion TouchPanel::image(const ImageBuffer& src,const std::string& fit,
                             const std::string& select,int min_size,const std::string& id) {
    auto s=packed(src);
    if (fit!="contain" && fit!="cover" && fit!="stretch")
        throw std::invalid_argument("[GUI] Expected contain, cover or stretch");
    if (!select.empty() && select!="roi" && select!="point")
        throw std::invalid_argument("[GUI] Expected point or roi selection");
    if (min_size<1 || min_size>16384) throw std::invalid_argument("[GUI] Invalid min_size");
    const auto r=next(132);
    if (!visible(r)) return {};
    int x=int(r.x),y=int(r.y),w=int(r.w),h=int(r.h);
    s.sw=src.width;s.sh=src.height;
    const bool wide=s.sw*h>s.sh*w;
    if (fit=="contain") {
        if (wide) {h=scaled(w,s.sh,s.sw);y+=(int(r.h)-h)/2;}
        else {w=scaled(h,s.sw,s.sh);x+=(int(r.w)-w)/2;}
    } else if (fit=="cover") {
        if (wide) {s.sw=scaled(s.sh,w,h);s.sx=(src.width-s.sw)/2;}
        else {s.sh=scaled(s.sw,h,w);s.sy=(src.height-s.sh)/2;}
    }
    if (w<1 || h<1) return {};
    if (w<r.w || h<r.h || s.channels==4) fill(r,0,colors.bg);
    const auto dst=nk_rect(x,y,w,h);
    const auto v=overlap(dst,clip);
    if (v.w<1 || v.h<1) return {};
    if (sprites.size()>=128) throw std::invalid_argument("[GUI] Too many visible images");
    bufstate::prepare_cpu_read(src);
    s.lease=src.retain_storage();
    if (!s.lease.use_count()) throw std::invalid_argument("[GUI] Cannot retain unowned source pixels");
    s.data=static_cast<const uint8_t*>(src.get_data());
    s.visible={int(v.x),int(v.y),int(v.w),int(v.h)};
    const auto ref=nk_image_id(int(sprites.size()));
    sprites.emplace_back(std::move(s));
    nk_draw_image(canvas,dst,&ref,nk_rgb(255,255,255));
    if (select.empty()) return {};
    const auto& img=sprites.back();
    const bool box=select=="roi";
    const auto pos=select_region(dst,box,box?min_size:1,id,{img.sx,img.sy,img.sw,img.sh});
    if (!pos[2]) return {};
    const int dx=pos[0]-x,dy=pos[1]-y;
    if (!box) return {img.sx+(2*dx+1)*img.sw/(2*w),img.sy+(2*dy+1)*img.sh/(2*h),1,1};
    // Edges round outwards, so a selection reaching the edge of a scaled
    // preview includes the last source pixel even when downscaling.
    const int l=dx*img.sw/w,t=dy*img.sh/h;
    return {img.sx+l,img.sy+t,((dx+pos[2])*img.sw+w-1)/w-l,((dy+pos[3])*img.sh+h-1)/h-t};
}
std::vector<int> TouchPanel::histogram(const ImageBuffer& src,const std::string& label,int bins,
        int stride,const std::string& channel,TouchRegion region,const std::string& color) {
    check();
    const auto s=packed(src);
    if (bins<2 || bins>192 || stride<1 || stride>64)
        throw std::invalid_argument("[GUI] Expected 2..192 bins and a stride of 1..64");
    if (region==TouchRegion{}) region={0,0,src.width,src.height};
    const auto [x,y,w,h]=region;
    if (x<0 || y<0 || w<=0 || h<=0 || x>src.width-w || y>src.height-h)
        throw std::invalid_argument("[GUI] Histogram region must be inside the image");
    int offset=-1;
    if (channel=="r") offset=s.red;
    else if (channel=="g") offset=1;
    else if (channel=="b") offset=2-s.red;
    else if (channel!="luma") throw std::invalid_argument("[GUI] Channel must be luma, r, g or b");
    if (s.channels==1) offset=0;
    bufstate::prepare_cpu_read(src);
    const auto* data=static_cast<const uint8_t*>(src.get_data());
    std::vector<int> counts(bins);
    Levels levels;
    for (int j=y;j<y+h;j+=stride) {
        const auto* row=data+size_t(j)*s.pitch+size_t(x)*s.channels;
        levels.line(row,w,s.channels,s.red,offset,stride);
    }
    uint64_t sum=0;
    for (int i=0;i<256;++i) {
        unsigned n=0;
        for (const auto& lane:levels.cells) n+=lane[i];
        sum+=uint64_t(i)*n;
        counts[(i*bins)>>8]+=int(n);
    }
    const int samples=((w+stride-1)/stride)*((h+stride-1)/stride);
    auto value=std::to_string((sum+samples/2)/samples);
    const auto high=*std::max_element(counts.begin(),counts.end());
    chart(label,value,std::vector<float>(counts.begin(),counts.end()),0,float(high),color,true);
    return counts;
}
} // namespace visiong::gui
