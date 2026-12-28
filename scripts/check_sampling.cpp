// SPDX-License-Identifier: LGPL-3.0-or-later
// Compare optimized paths with the target OpenCV build. No models or frames are saved.
#include "npu/internal/linear_sampling.h"
#include <cstdio>

using namespace visiong::npu::sampling;
int main() {
    cv::RNG rng(12345);
    int tested = 0;
    cv::Mat base(370, 680, CV_8UC3);
    rng.fill(base, cv::RNG::UNIFORM, 0, 256);
    const cv::Mat source = base(cv::Rect(7,5,640,360));
    const cv::Scalar color(1.5, 144.6, 254.1);
    for (int target : {127, 255}) {
        for (int n : {70,127,128,201,253,254,255,256,280,318,320,361,420,484,500,501,509,510,511,525,612,749,900,1023}) {
            for (auto center : {cv::Point(0,0),cv::Point(300,180),cv::Point(637,354),cv::Point(160,359)}) {
                const int x = center.x-n/2, y = center.y-n/2;
                cv::Rect region(x,y,n,n);
                const auto visible = region & cv::Rect(0,0,source.cols,source.rows);
                cv::Mat patch(n,n,CV_8UC3,color);
                source(visible).copyTo(patch(visible - region.tl()));
                cv::Mat expected;
                cv::resize(patch, expected, {target,target});
                auto actual = search_patch(source,region,target,color);
                const double error = cv::norm(expected,actual,cv::NORM_INF);
                if (error != 0) {
                    std::printf("FAIL search %d,%d size %d -> %d max %g\n",x,y,n,target,error);
                    return 1;
                }
                ++tested;
            }
        }
    }
    std::printf("PASS %d search regions, byte identical to padded OpenCV resize\n",tested);
    int projections=0;
    for(int w : {310, 426, 639, 818}) for (int h : {168, 208, 318, 359}) {
        for (int trial=0; trial<5; ++trial) {
            float x=trial?float(rng.uniform(0.,130.)):0.f;
            float y=trial?float(rng.uniform(0.,80.)):0.f;
            const cv::Point2f from[]={{x,y},{639-x,0},{639,359-y},{0,359}};
            const cv::Point2f to[]={{0,0},{float(w-1),0},{float(w-1),float(h-1)},{0,float(h-1)}};
            const auto transform=cv::getPerspectiveTransform(from,to);
            const int width=int(std::ceil(48.f*(float(w)/h)));
            cv::Mat expected, full, output(48,320,CV_8UC3);
            cv::Mat active = output.colRange(0,width);
            if (!sparse_warp(source, transform,{w,h},active)) continue;
            cv::warpPerspective(source,full,transform,{w,h},cv::INTER_LINEAR,cv::BORDER_REPLICATE);
            cv::resize(full,expected,active.size());
            double error = cv::norm(expected,active,cv::NORM_INF);
            if(error!=0){
                std::printf("FAIL projection %d,%d trial %d max %g\n",w,h,trial,error);
                return 1;
            }
            ++projections;
        }
    }
    std::printf("PASS %d quadrilaterals, byte identical to warp and resize\n", projections);
    return projections == 80 ? 0 : 2;
}
