// SPDX-License-Identifier: LGPL-3.0-or-later
// No RKNN runtime required. Cross compile with -mfpu=neon to check SIMD too.
#include "npu/internal/yolo11_decode.h"

#include <cassert>
#include <cstdio>
#include <limits>
#include <random>

using namespace visiong::npu::split11;

namespace {
struct Storage {
    std::vector<int8_t> bytes;
    Tensor view;
    Storage(int w,int h,int n,int zp = 0,float scale = .05f)
        : bytes((w+3)*(h+2)*16*n,127),
          view(Tensor::bind(bytes.data(),bytes.size(),w,h,n,w+3,h+2,zp,scale)) {}
    int8_t& val(int x,int y,int c) {
        return bytes[y*view.pitch+x*16+c/16*view.plane+c%16];
    }
};
template <class F> void rejected(F f) {
    try { f(); assert(false); } catch (const std::invalid_argument&) {}
}

void geometry() {
    int8_t b[64]{};
    const auto plain = Tensor::bind(b,64,2,1,2,0,0,0,1);
    assert(plain.at(1,0,1)==b+48);
    rejected([&]{ Tensor::bind(b,63,2,1,2,0,0,0,1); });
    rejected([&]{ Tensor::bind(b,64,2,1,2,1,1,0,1); });
    rejected([&]{ Tensor::bind(b,64,2,1,2,0,0,-129,1); });
    rejected([&]{ Tensor::bind(b,64,2,1,2,0,0,0,std::numeric_limits<float>::quiet_NaN()); });
    rejected([&]{ Tensor::bind(b,64,2,1,2,2147483647,2147483647,0,1); });
}

void filter() {
    // Padded channels read 127. They must never win the score reduction.
    Storage reg(4,2,4,3,1), cls(4,2,5,-128,1.f/256), aux(4,2,4,3,.125f);
    for (int y=0; y<2; ++y) for (int x=0; x<4; ++x) {
        for (int j=0;j<64;++j) reg.val(x,y,j) = j%16==2 ? 127 : -128;
        for (int j=0;j<80;++j) cls.val(x,y,j) = -128;
    }
    cls.val(0,0,63)=64;
    cls.val(0,0,79)=64;
    cls.val(1,0,63)=50;
    cls.val(1,1,4)=64;
    cls.val(2,0,79)=-64;
    cls.val(3,1,0)=-65;
    Selector selector;
    for (int i=0; i<3; ++i)
        selector.levels[i].setup(reg.view,cls.view,aux.view,8,80,i==0 ? .25f : 1.f);
    const Box visible{0,0,32,16};
    for (bool simd : {false,true}) {
        auto& kept = selector.select(.45f,visible,simd);
        assert(kept.size()==3 && kept[0].cell.cls==63 && kept[1].cell.cls==4);
        assert(kept[2].cell.cls==79 && kept[2].cell.score==.25f);
        assert(kept[0].box.x0==-12 && kept[0].box.y1==20);
        assert(selector.select(1,visible,simd).size()==4);
        assert(selector.select(.5f,{80,80,100,100},simd).empty());
    }
    rejected([&]{selector.select(-.1f,visible);});
    Storage one(4,2,1,0,.01f);
    auto& level = selector.levels[0];
    level.setup(reg.view,one.view,aux.view,8,1,.2f);
    one.val(1,1,0)=7;
    assert(level.maximum(one.view.at(1,1),true)==7);
    // Joint 5 crosses from channel block 0 to block 1.
    aux.val(1,1,15)=5; aux.val(1,1,16)=-1; aux.val(1,1,17)=3;
    const auto joint = level.joint({1,1,0,0,1},5);
    assert(joint[0]==12 && joint[1]==0 && joint[2]==.5f);
}

void blocks() {
    std::mt19937 rng(554);
    for (int w: {1,3,4,5,7,8,15,20,40,80,81}) {
        Storage reg(w,6,4), cls(w,6,5,-128,1.f/256), aux(w,6,2);
        Level l;
        for (int threshold : {0,1,128,253,255,256}) {
            l.setup(reg.view,cls.view,aux.view,8,80,threshold/256.f);
            for (auto& b: cls.bytes) b=int(rng()%256)-128;
            // Force a survival in each possible lane with pre/post gaps.
            for (int x=0; x<w; ++x) {
                for (int c=0; c<80; ++c) cls.val(x,0,c)=-128;
                if (x%5==1) cls.val(x,0,(x*17)%80)=127;
            }
            std::vector<Candidate> a,b;
            l.collect(0,a,false);
            l.collect(0,b,true);
            assert(a.size()==b.size());
            for (size_t i=0;i<a.size();++i) {
                assert(a[i].x==b[i].x && a[i].y==b[i].y && a[i].cls==b[i].cls && a[i].score==b[i].score);
            }
        }
    }
}

void dot() {
    std::mt19937 rng(1106);
    for (int z : {-128,-9,0,84,127}) {
        Storage aux(2,2,2,z), proto(73,2,2,-1-z);
        for (auto& c : aux.bytes) c=int(rng()%256)-128;
        for (auto& c : proto.bytes) c=int(rng()%256)-128;
        MaskWeights k(aux.view,1,1,proto.view.zp);
        for (int n=1;n<=72;++n) {
            float scalar[73]{},simd[73]{};
            k.row(proto.view.at(1,1),proto.view.at(1,1,1),scalar,n,false);
            k.row(proto.view.at(1,1),proto.view.at(1,1,1),simd,n,true);
            assert(simd[n]==0 && scalar[n]==0);
            for (int i=0;i<n;++i) {
                int v=0;
                for (int c=0;c<32;++c)
                    v+=(aux.val(1,1,c)-aux.view.zp)*(proto.val(i+1,1,c)-proto.view.zp);
                assert(int(scalar[i])==v && scalar[i]==simd[i]);
            }
        }
    }
}

void masks() {
    std::mt19937 rng(129);
    // Include exact crossings at pixel centers and degenerate 1-pixel axes.
    for (int i=0;i<800;++i) {
        const int w=1+rng()%23,h=1+rng()%16;
        const int width=1+rng()%100,height=1+rng()%64;
        const float dx=(rng()%23+1)/8.f,dy=(rng()%19+1)/8.f;
        const float x0=(int(rng()%32)-16)/8.f,y0=(int(rng()%32)-16)/8.f;
        std::vector<float> values(w*h);
        for (auto& v:values) v=int(rng()%23)-11;
        if (i%3==1) {
            for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) {
                const int d = (x-w/2)*(x-w/2)+(y-h/2)*(y-h/2);
                values[y*w+x] = float(std::min(d-2, 30-d));
            }
        }
        std::vector<unsigned char> bits(width*height);
        int row=-1,end=0;
        rasterize(values.data(),w,h,x0,y0,dx,dy,width,height,[&](int y,int a,int b) {
            assert(y>=row && y<height && a>=0 && b>a && b<=width);
            assert(y!=row || a>=end);
            row=y; end=b;
            std::fill(bits.begin()+y*width+a,bits.begin()+y*width+b,1);
        });
        for (int y=0;y<height;++y) for (int x=0;x<width;++x) {
            const float u=std::clamp(x0+x*dx,0.f,float(w-1));
            const float v=std::clamp(y0+y*dy,0.f,float(h-1));
            const auto interp=[&](int r) {
                const float f=u-int(u);
                return values[r*w+int(u)]*(1-f)+values[r*w+std::min(int(u)+1,w-1)]*f;
            };
            const float f=v-int(v);
            const float value=interp(int(v))*(1-f)+interp(std::min(int(v)+1,h-1))*f;
            assert(bits[y*width+x]==(value>0.f));
        }
    }
}
} // namespace

int main() {
    geometry(); filter(); blocks(); dot(); masks();
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    std::puts("PASS YOLO11 scalar + NEON, DFL, NMS, joints and masks");
#else
    std::puts("PASS YOLO11 DFL, NMS, joints and masks");
#endif
}
