// SPDX-License-Identifier: LGPL-3.0-or-later
#include "visiong/npu/NPU.h"
#include "visiong/core/ImageBuffer.h"
#include "visiong/core/BufferStateMachine.h"
#include "visiong/common/pixel_format.h"
#include "internal/segment_mask.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace {
uint8_t over(uint8_t d, int value, int a) {
    return uint8_t((int(d)*(256-a)+value*a+128) >> 8);
}

template<int Channels>
void blend(uint8_t* dst, int n, const uint8_t* color, int alpha) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (n >= 8) {
        auto channel = [alpha](uint8x8_t value, int c) {
            if (alpha == 256) return vdup_n_u8(c);
            const auto b = vmull_u8(value,vdup_n_u8(256-alpha));
            return vrshrn_n_u16(vaddq_u16(b,vdupq_n_u16(c*alpha)),8);
        };
        for (; n>=8; n-=8, dst+=8*Channels) {
            if constexpr (Channels==1) {
                vst1_u8(dst,channel(vld1_u8(dst),color[0]));
            } else {
                auto v = vld3_u8(dst);
                for (int c=0;c<3;++c) v.val[c] = channel(v.val[c],color[c]);
                vst3_u8(dst,v);
            }
        }
    }
#endif
    for (; n>0; --n, dst+=Channels)
        for (int c=0; c<Channels; ++c) dst[c] = over(dst[c],color[c],alpha);
}

void paint(ImageBuffer& image, const SegmentMask& mask, int x, int y, Detection::Color color, int alpha) {
    if (!mask.area || !alpha) return;
    auto [r,g,b] = color;
    const bool yuv = image.format == RK_FMT_YUV420SP;
    const bool single = yuv || visiong::is_gray8_format(image.format);
    const uint8_t luma = (77*r+150*g+29*b+128)>>8;
    const uint8_t u = std::clamp(128+((-43*r-85*g+128*b+128)>>8),0,255);
    const uint8_t v = std::clamp(128+((128*r-107*g-21*b+128)>>8),0,255);
    if (image.format == RK_FMT_BGR888) std::swap(b,r);
    const uint8_t rgb[]{r,g,b};
    const int pitch = image.w_stride;
    // For 4:2:0, accumulate coverage for one chroma row. Blend each UV pair
    // just once even if both luma rows are entirely inside the mask.
    std::vector<uint8_t> coverage(yuv ? (image.width+1)/2 : 0);
    visiong::bufstate::prepare_cpu_write(image,visiong::bufstate::AccessIntent::ReadModifyWrite);
    auto* ptr = static_cast<uint8_t*>(image.get_data());
    int chroma = -1, first = image.width, last = 0;
    auto flush = [&]() {
        if (chroma < 0) return;
        auto* uv = ptr + size_t(image.h_stride+chroma)*pitch;
        for (int i=first; i<last; ++i) {
            const int a = (alpha*coverage[i]+2)/4;
            uv[2*i] = over(uv[2*i],u,a);
            uv[2*i+1] = over(uv[2*i+1],v,a);
            coverage[i] = 0;
        }
        first = image.width; last = 0;
    };
    for (const auto run : mask.runs) {
        const int row = y+run.y;
        const int l = std::max(0,x+run.left), end = std::min(image.width,x+run.right);
        if (row < 0 || row >= image.height || end <= l) continue;
        const auto offset = size_t(row)*pitch+l;
        if (single) blend<1>(ptr+offset,end-l,&luma,alpha);
        else blend<3>(ptr+3*offset,end-l,rgb,alpha);
        if (!yuv) continue;
        if (row/2 != chroma) { flush(); chroma = row/2; }
        const int lo = l/2, hi = (end+1)/2;
        first = std::min(first,lo);
        last = std::max(last,hi);
        for (int i=lo; i<hi; ++i) coverage[i] += 2;
        if (l&1) --coverage[lo];
        if (end&1) --coverage[hi-1];
    }
    flush();
    visiong::bufstate::mark_cpu_write(image);
}
void check_target(ImageBuffer& image) {
    if (!image.is_valid() || (image.format != RK_FMT_RGB888 && image.format != RK_FMT_BGR888 &&
        image.format != RK_FMT_YUV420SP && !visiong::is_gray8_format(image.format)))
        throw std::invalid_argument("Detection.draw needs a valid RGB, BGR, NV12 or gray image");
    if (image.format == RK_FMT_YUV420SP && ((image.width|image.height|image.w_stride|image.h_stride)&1))
        throw std::invalid_argument("NV12 drawing needs even sizes and strides");
    image.make_overlay_writable();
}

// Try positions near each box before hiding a lower-confidence label. All
// labels are painted last, so a second mask or skeleton cannot cover them.
void caption(ImageBuffer& im, const Detection& det, Detection::Color color,
             std::vector<cv::Rect>& used) {
    const auto [x,y,w,h] = det.box;
    if (x>=im.width || y>=im.height || x+w<=0 || y+h<=0) return;
    const bool tiny = im.width < 480 || im.height < 300;
    const double scale = tiny ? .35 : .44;
    const auto percent = std::to_string(int(det.score*100+.5f))+"%";
    std::string text = (det.label.empty() ? std::to_string(det.class_id) : det.label)+" "+percent;
    int baseline = 0;
    auto measure = [&] {
        return cv::getTextSize(text,cv::FONT_HERSHEY_SIMPLEX,scale,1,&baseline);
    };
    auto size = measure();
    if (size.width+8>im.width) {
        text=percent;
        size=measure();
    }
    const int cw=size.width+8, ch=size.height+baseline+6;
    if (cw>im.width || ch>im.height) return;
    const int xs[]{x,x+w-cw,x+(w-cw)/2};
    const int ys[]{y-ch,y-2*ch-2,y+h,y,y+h-ch};
    for (int ty:ys) for (int tx:xs) {
        if (ty<0 || ty+ch>im.height) continue;
        const int lx=std::clamp(tx,0,im.width-cw);
        const cv::Rect candidate(lx-1,ty-1,cw+2,ch+2);
        if (std::any_of(used.begin(),used.end(),[&](const auto& rect){
            return !(rect & candidate).empty();
        })) continue;
        used.push_back(candidate);
        im.draw_rectangle(lx,ty,cw,ch,color,1,true);
        const auto [r,g,b] = color;
        const Detection::Color ink = (r*77+g*150+b*29>34000) ?
            Detection::Color{8,18,28} : Detection::Color{251,253,255};
        im.draw_string(lx+4,ty+(im.format==RK_FMT_YUV420SP ? 1 : 0),text,ink,scale,1);
        return;
    }
}
} // namespace

size_t Detection::mask_area() const noexcept {
    return mask ? mask->area : 0;
}

void Detection::copy_mask(unsigned char* data, size_t bytes) const {
    if (!mask || !data || mask->width != std::get<2>(box) || mask->height != std::get<3>(box) ||
        bytes < size_t(mask->width)*mask->height)
        throw std::invalid_argument("Missing mask or incorrect destination size");
    std::memset(data,0,size_t(mask->width)*mask->height);
    for (const auto run : mask->runs)
        std::memset(data+size_t(run.y)*mask->width+run.left,255,run.right-run.left);
}

void Detection::draw(ImageBuffer& image, Color color, float alpha, float keypoint_threshold,
                     bool show_box, bool show_label, int thickness) const {
    if (!image.is_valid() || !(alpha >= 0 && alpha <= 1) ||
        !(keypoint_threshold >= 0 && keypoint_threshold <= 1) || thickness < 1 || thickness > 32)
        throw std::invalid_argument("Invalid image or detection drawing options");
    check_target(image);
    const auto [x,y,w,h] = box;
    if (mask) paint(image,*mask,x,y,color,int(alpha*256+.5f));
    else if (mask_points.size() > 1 && alpha > 0) {
        auto last = mask_points.back();
        for (const auto& p : mask_points) {
            image.draw_line(int(std::get<0>(last)),int(std::get<1>(last)),
                            int(std::get<0>(p)),int(std::get<1>(p)),color,thickness);
            last = p;
        }
    }
    if (show_box && w > 0 && h > 0) image.draw_rectangle(box,color,thickness,false);
    if (keypoints.size()==17) {
        constexpr int edges[][2] = {{15,13},{13,11},{16,14},{14,12},{11,12},{5,11},{6,12},
                                    {5,6},{5,7},{6,8},{7,9},{8,10},{1,2},{0,1},{0,2},
                                    {1,3},{2,4},{3,5},{4,6}};
        for (const auto& edge : edges) {
            const auto [ax,ay,pa] = keypoints[edge[0]];
            const auto [bx,by,pb] = keypoints[edge[1]];
            if (pa >= keypoint_threshold && pb >= keypoint_threshold)
                image.draw_line(int(ax+.5f),int(ay+.5f),int(bx+.5f),int(by+.5f),color,thickness);
        }
    }
    for (const auto& [px,py,p] : keypoints) {
        if (p >= keypoint_threshold)
            image.draw_circle(int(px+.5f),int(py+.5f),thickness+1,{255,190,61},1,true);
    }
    for (const auto& [px,py] : landmarks)
        image.draw_circle(int(px+.5f),int(py+.5f),thickness+1,color,1,true);
    if (show_label) {
        std::vector<cv::Rect> used;
        caption(image,*this,color,used);
    }
}

void Detection::draw_all(ImageBuffer& image, const std::vector<Detection>& objects) {
    if (objects.empty()) return;
    check_target(image);
    constexpr Color colors[] = {{50,226,172},{255,176,69},{94,190,255},{255,125,157},
                                {192,163,255},{225,224,89},{98,230,244}};
    std::vector<size_t> order(objects.size());
    std::iota(order.begin(), order.end(),0);
    // Assign colors from left to right. Small score fluctuations won't swap
    // all the colors between otherwise static frames.
    std::stable_sort(order.begin(), order.end(), [&](size_t a,size_t b) {
        return std::get<0>(objects[a].box) < std::get<0>(objects[b].box);
    });
    std::vector<Color> palette(objects.size());
    for (size_t i=0; i<order.size(); ++i) palette[order[i]]=colors[i%std::size(colors)];
    const int thickness = image.width < 480 || image.height < 300 ? 1 : 2;
    for (size_t i=objects.size(); i-- > 0;) {
        const auto& o = objects[i];
        if (o.mask) paint(image,*o.mask,std::get<0>(o.box),std::get<1>(o.box),palette[i],99);
    }
    for (size_t i=objects.size(); i-- > 0;) {
        const auto& o = objects[i];
        o.draw(image,palette[i],o.mask ? 0.f : .42f,.5f,true,false,thickness);
    }
    std::vector<cv::Rect> used;
    for (size_t i=0;i<objects.size(); ++i) caption(image,objects[i],palette[i],used);
}
