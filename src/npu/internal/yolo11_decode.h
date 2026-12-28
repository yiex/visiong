// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// Raw YOLO11 heads in Rockchip's native NC1HWC2 format. Each plane has
// sixteen interleaved channels. No tensor-wide transpose or float conversion.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace visiong::npu::split11 {

struct Tensor {
    const int8_t* data{};
    int w{}, h{}, groups{}, zp{};
    size_t pitch{}, plane{};
    float scale{};

    static Tensor bind(const void* p, size_t bytes, int width, int height, int blocks,
                       int ws, int hs, int zero, float scale) {
        if (!ws) ws = width;
        if (!hs) hs = height;
        if (!p || width < 1 || height < 1 || ws < width || hs < height || blocks < 1 ||
            zero < -128 || zero > 127 || !(scale > 0.f) || !std::isfinite(scale) || scale > 1024 ||
            size_t(ws) > bytes / 16 / size_t(hs) / size_t(blocks))
            throw std::invalid_argument("Invalid YOLO11 NC1HWC2 tensor geometry or quantization");
        return {static_cast<const int8_t*>(p), width,height,blocks,zero,
                size_t(ws)*16,size_t(ws)*16*hs,scale};
    }

    const int8_t* at(int x,int y,int group = 0) const {
        return data + size_t(group)*plane + size_t(y)*pitch + size_t(x)*16;
    }

    float scalar(const int8_t* cell,int index) const {
        return (int(cell[(index/16)*plane + index%16])-zp)*scale;
    }
};

struct Box {
    float x0,y0,x1,y1;
    float area() const { return (x1-x0)*(y1-y0); }

    bool overlaps(const Box& other,float iou) const {
        const float w = std::min(x1,other.x1)-std::max(x0,other.x0);
        const float h = std::min(y1,other.y1)-std::max(y0,other.y0);
        if (w <= 0 || h <= 0) return false;
        const float intersection = w*h;
        return intersection > iou*(area()+other.area()-intersection);
    }
};

struct Candidate {
    int x,y,level,cls;
    float score;
    bool operator<(const Candidate& b) const {
        if (score != b.score) return score > b.score;
        if (level != b.level) return level < b.level;
        return y == b.y ? x < b.x : y < b.y;
    }
};
struct Selected { Candidate cell; Box box; };

struct Level {
    Tensor box, score, extra;
    int stride{}, classes{}, cutoff{};
    std::array<float,256> exp_table{};
    std::array<float,256> visibility{};

    void setup(Tensor reg,Tensor cls,Tensor aux,int step,int nc,float threshold) {
        if (step <= 0 || nc <= 0 || nc > 256 || reg.groups != 4 || cls.groups != (nc+15)/16 ||
            cls.w != reg.w || cls.h != reg.h || aux.w != reg.w || aux.h != reg.h ||
            !reg.data || !cls.data || !aux.data ||
            !(threshold >= 0 && threshold <= 1) || !std::isfinite(threshold))
            throw std::invalid_argument("Inconsistent YOLO11 head layout");
        box = reg; score = cls; extra = aux;
        stride = step; classes = nc;
        // First representable probability at or above the threshold.
        cutoff = -128;
        while (cutoff <= 127 && (cutoff-score.zp)*score.scale < threshold) ++cutoff;
        for (int i = 0; i < 256; ++i) {
            exp_table[i] = std::exp(-i*box.scale);
            const float z = (i - 128 - aux.zp)*aux.scale;
            visibility[i] = 1.f/(1.f+std::exp(-std::clamp(z,-80.f,80.f)));
        }
    }

    // A single class uses the first byte. Padding lanes in partial blocks
    // are never valid scores, even if they contain large positive values.
    int maximum(const int8_t* p,bool neon) const {
        if (classes == 1) return p[0];
        int best = -128, block = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        if (neon && classes >= 16) {
            int8x16_t m = vld1q_s8(p);
            for (block = 1; block < classes/16; ++block)
                m = vmaxq_s8(m,vld1q_s8(p+block*score.plane));
            auto t = vmax_s8(vget_low_s8(m),vget_high_s8(m));
            t = vpmax_s8(t,t);
            t = vpmax_s8(t,t);
            t = vpmax_s8(t,t);
            best = vget_lane_s8(t,0);
        }
#else
        (void)neon;
#endif
        for (; block < score.groups; ++block) {
            auto row = p + block*score.plane;
            const int count = std::min(16,classes-block*16);
            best = std::max(best,int(*std::max_element(row,row+count)));
        }
        return best;
    }

    void collect(int index,std::vector<Candidate>& results,bool neon=true) const {
        if (cutoff > 127) return;
        for (int y=0; y<score.h; ++y) {
            const int8_t* p = score.at(0,y);
            for (int x=0; x<score.w; ++x,p+=16) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
                // On COCO most groups have no surviving class. Four cells
                // share a single threshold test and only hits need argmax.
                if (neon && classes == 80 && !(x&3) && x+4 <= score.w) {
                    auto group_max = [](const int8_t* q) {
                        const auto a = vmaxq_s8(vld1q_s8(q),vld1q_s8(q+16));
                        const auto b = vmaxq_s8(vld1q_s8(q+32),vld1q_s8(q+48));
                        return vmaxq_s8(a,b);
                    };
                    const auto a = vmaxq_s8(group_max(p),group_max(p+score.plane));
                    const auto b = vmaxq_s8(group_max(p+2*score.plane),group_max(p+3*score.plane));
                    const auto m = vmaxq_s8(vmaxq_s8(a,b),group_max(p+4*score.plane));
                    const auto hit = vcgeq_s8(m,vdupq_n_s8(cutoff));
                    const auto bits = vreinterpret_u32_u8(vorr_u8(vget_low_u8(hit),vget_high_u8(hit)));
                    if (!(vget_lane_u32(bits,0)|vget_lane_u32(bits,1))) {
                        x += 3;
                        p += 3*16;
                        continue;
                    }
                }
#endif
                const int best = maximum(p,neon);
                if (best < cutoff) continue;
                int cls = 0;
                while (cls < classes && p[(cls/16)*score.plane+cls%16] != best) ++cls;
                if (cls == classes) continue;
                results.push_back({x,y,index,cls,std::clamp((best-score.zp)*score.scale,0.f,1.f)});
            }
        }
    }

    float distance(const int8_t* p) const {
        // The zero point cancels in softmax. Shifting by the maximum keeps
        // each lookup in [0,255] and at least one term is exactly 1.
        const int peak = *std::max_element(p,p+16);
        float sum = 0, weighted = 0;
        for (int j = 0; j<16; ++j) {
            const float e = exp_table[peak-p[j]];
            sum += e;
            weighted += j*e;
        }
        return weighted / sum;
    }

    Box decode(const Candidate& c) const {
        const auto* p = box.at(c.x,c.y);
        const float x = c.x+.5f, y = c.y+.5f;
        return {(x-distance(p))*stride,(y-distance(p+box.plane))*stride,
                (x+distance(p+2*box.plane))*stride,(y+distance(p+3*box.plane))*stride};
    }

    std::array<float,3> joint(const Candidate& c,int j) const {
        const int8_t* p = extra.at(c.x,c.y);
        const int k = 3*j;
        const int8_t v = p[((k+2)/16)*extra.plane+(k+2)%16];
        return {(c.x+2*extra.scalar(p,k))*stride,(c.y+2*extra.scalar(p,k+1))*stride,
                visibility[int(v)+128]};
    }
};

class Selector {
    std::vector<Candidate> candidates;
    std::vector<Selected> kept;

public:
    std::array<Level,3> levels{};

    const std::vector<Selected>& select(float nms,const Box& visible, bool neon=true) {
        if (!(nms >= 0 && nms <= 1) || !std::isfinite(nms))
            throw std::invalid_argument("Invalid YOLO11 NMS threshold");
        candidates.clear();
        kept.clear();
        for (int i=0; i<3; ++i) levels[i].collect(i,candidates,neon);
        constexpr size_t limit = 1024;
        if (candidates.size() > limit) {
            std::nth_element(candidates.begin(),candidates.begin()+limit,candidates.end());
            candidates.resize(limit);
        }
        std::sort(candidates.begin(),candidates.end());
        for (const Candidate& c : candidates) {
            Box b = levels[c.level].decode(c);
            if (b.x1 <= visible.x0 || b.y1 <= visible.y0 || b.x0 >= visible.x1 ||
                b.y0 >= visible.y1 || b.x0 >= b.x1 || b.y0 >= b.y1) continue;
            bool suppress = false;
            for (const auto& prev : kept) {
                if (c.cls == prev.cell.cls && b.overlaps(prev.box,nms)) {
                    suppress = true;
                    break;
                }
            }
            if (suppress) continue;
            kept.push_back({c,b});
            if (kept.size() >= 128) break;
        }
        return kept;
    }
};

struct MaskWeights {
    int16_t weights[32]{};
    int bias = 0;

    MaskWeights(const Tensor& aux, int x,int y,int prototype_zero) {
        for (int i = 0; i < 32; ++i) {
            weights[i] = int(aux.at(x,y,i/16)[i%16])-aux.zp;
            bias -= prototype_zero*weights[i];
        }
    }

    int dot(const int8_t* a,const int8_t* b) const {
        int total = bias;
        for (int i=0; i<16; ++i) total += weights[i]*a[i] + weights[i+16]*b[i];
        return total;
    }

    // Only the sign of a linear combination is needed at threshold 0.5.
    // Both quantization scales are positive and common to all pixels, so
    // interpolation and thresholding can use the unscaled dot products.
    void row(const int8_t* a,const int8_t* b,float* dst,int count,bool neon=true) const {
        int i = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        if (neon && count >= 4) {
            const auto w0 = vld1q_s16(weights), w1 = vld1q_s16(weights+8);
            const auto w2 = vld1q_s16(weights+16), w3 = vld1q_s16(weights+24);
            auto add = [](int32x4_t sum, int16x8_t w, int8x8_t v) {
                const auto x = vmovl_s8(v);
                sum = vmlal_s16(sum,vget_low_s16(w),vget_low_s16(x));
                return vmlal_s16(sum,vget_high_s16(w),vget_high_s16(x));
            };
            auto one = [&](int offset) {
                const auto u = vld1q_s8(a+offset), v = vld1q_s8(b+offset);
                auto sum = add(vdupq_n_s32(0),w0,vget_low_s8(u));
                sum = add(sum,w1,vget_high_s8(u));
                sum = add(sum,w2,vget_low_s8(v));
                return add(sum,w3,vget_high_s8(v));
            };
            auto pair = [](int32x4_t x,int32x4_t y) {
                return vpadd_s32(vadd_s32(vget_low_s32(x),vget_high_s32(x)),
                                 vadd_s32(vget_low_s32(y),vget_high_s32(y)));
            };
            for (; i+4<=count; i+=4, a+=64, b+=64) {
                const auto left = pair(one(0),one(16)), right = pair(one(32),one(48));
                auto sum = vaddq_s32(vcombine_s32(left,right),vdupq_n_s32(bias));
                vst1q_f32(dst+i,vcvtq_f32_s32(sum));
            }
        }
#else
        (void)neon;
#endif
        for (; i<count; ++i, a+=16, b+=16) dst[i] = float(dot(a,b));
    }
};

// A bilinear mask has at most one sign change between adjacent prototype
// columns at a fixed output y. Solve for crossings and emit runs directly.
// This avoids both an image-size float temporary and an image-size scan.
template<class Emit>
void rasterize(const float* logits, int w,int h, float x0,float y0, float dx,float dy,
               int width,int height, Emit emit) {
    if (!logits || w <= 0 || h <= 0 || dx <= 0 || dy <= 0 || width <= 0 || height <= 0)
        throw std::invalid_argument("Invalid mask projection");
    // Several display rows normally interpolate between the same pair
    // of prototype rows. Columns with four equal signs can never contain
    // a crossing. Cache the remaining columns for this band only.
    std::array<int,512> edges;
    int previous = -1, count = 0;
    const bool cache = w <= int(edges.size()) && w >= 8 && height >= 2*h;
    for (int y=0; y<height; ++y) {
        const float v = std::clamp(y0+y*dy,0.f,float(h-1));
        const int top = int(v);
        const float f = v-top;
        const float* a = logits + top*w;
        const float* b = logits + std::min(top+1,h-1)*w;
        if (cache && top != previous) {
            previous = top;
            count = 0;
            bool pa = a[0]>0, pb = b[0]>0;
            for (int j=1; j<w; ++j) {
                const bool ca=a[j]>0, cb=b[j]>0;
                if ((pa!=ca) | (pb!=cb) | (ca!=cb)) edges[count++] = j;
                pa=ca;
                pb=cb;
            }
        }
        int first = 0;
        auto cross = [&](int j,float left,float right) {
            if ((left>0) == (right>0)) return;
            const float at = (float(j-1)-x0+left/(left-right))/dx;
            const int x = std::clamp(int(right>0 ? std::floor(at)+1 : std::ceil(at)),0,width);
            if (right>0) first=x;
            else if (x>first) emit(y,first,x);
        };
        auto value = [&](int j){return a[j]+f*(b[j]-a[j]);};
        if (cache && count < w/2) {
            for (int i=0; i<count; ++i) {
                const int j=edges[i];
                cross(j,value(j-1),value(j));
            }
        } else {
            float left = value(0);
            for (int j=1; j<w; ++j) {
                const float right = value(j);
                cross(j,left,right);
                left = right;
            }
        }
        if (value(w-1)>0 && width>first) emit(y,first,width);
    }
}

}  // namespace visiong::npu::split11
