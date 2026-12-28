// SPDX-License-Identifier: LGPL-3.0-or-later
// Compare the native int8 kernels with their scalar implementations on ARM.
#include "npu/internal/yolo11_decode.h"

#include <chrono>
#include <cstdio>
#include <random>
#include <cassert>

using namespace visiong::npu::split11;

template<class F> double measure(int n,F fn) {
    using Clock=std::chrono::steady_clock;
    static volatile uint32_t guard;
    unsigned total=0;
    const auto start=Clock::now();
    for (int i=0;i<n;++i) total += fn(i);
    guard = total;
    if (guard == 0) std::abort();
    return std::chrono::duration<double,std::micro>(Clock::now()-start).count()/n;
}

int main() {
    std::mt19937 rng(1106);
    constexpr int w=80, h=80, cells=w*h;
    std::vector<int8_t> proto(cells*32), coeff(32), cls(cells*80), dfl(cells*64);
    for (auto& p:proto) p=int(rng()%190)-128;
    for (auto& p:coeff) p=int(rng()%256)-128;
    for (auto& p:cls) p=int(rng()%100)-128;
    for (int i=0;i<32;i++) cls[rng()%cls.size()]=122;
    auto pr=Tensor::bind(proto.data(),proto.size(),w,h,2,0,0,-108,.05f);
    auto co=Tensor::bind(coeff.data(),coeff.size(),1,1,2,0,0,13,.02f);
    MaskWeights weights(co,0,0,pr.zp);
    std::vector<float> logits(cells);
    auto dot=[&](bool neon) {
        return measure(80,[&](int i) {
            weights.row(pr.at(0,0,0),pr.at(0,0,1),logits.data(),cells,neon);
            return unsigned(int(logits[i%cells]));
        });
    };
    auto scores=Tensor::bind(cls.data(),cls.size(),w,h,5,0,0,-128,.0039f);
    auto reg=Tensor::bind(dfl.data(),dfl.size(),w,h,4,0,0,-22,.13f);
    Level l;
    l.setup(reg,scores,pr,8,80,.45f);
    std::vector<Candidate> candidates;
    auto scan=[&](bool neon) {
        return measure(100,[&](int) {
            candidates.clear();
            l.collect(0,candidates,neon);
            return unsigned(candidates.size());
        });
    };
    const double scalar=dot(false), simd=dot(true), sc=scan(false), sv=scan(true);
    std::printf("BENCH dot 80x80x32 us scalar %.1f NEON %.1f ratio %.2f\n",scalar,simd,scalar/simd);
    std::printf("BENCH score 80x80x80 us scalar %.1f NEON %.1f ratio %.2f\n",sc,sv,sc/sv);
    for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
        // Rounded silhouette with a hole and disjoint components.
        const float r=(x-37)*(x-37)+(y-40)*(y-40)*.5f;
        logits[y*w+x]=std::max(std::min(752.f-r,r-113.f),32.f-(x-69)*(x-69)-(y-70)*(y-70));
    }
    for (int n : {160,320,640,1080}) {
        const float step=float(w)/n;
        uint32_t area=0;
        const double us=measure(35,[&](int) {
            area=0;
            rasterize(logits.data(),w,h,.5f*(step-1),.5f*(step-1),step,step,n,n,
                      [&](int,int a,int b){area+=b-a;});
            return area;
        });
        std::printf("BENCH projected %dx%d us %.1f area %u\n",n,n,us,area);
    }
}
