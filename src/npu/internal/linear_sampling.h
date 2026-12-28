// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace visiong::npu::sampling {

// Match OpenCV INTER_LINEAR's 8-bit, 11-bit-coefficient path. The horizontal
// pass clamps at the edge. The vertical pass repeats the boundary row.
struct Pair {
    int lo, hi;
    int a, b;
};
inline std::vector<Pair> axis(int source, int dest, bool vertical) {
    std::vector<Pair> taps(dest);
    const double scale = 1.0 / (static_cast<double>(dest) / source);
    for (int d = 0; d < dest; ++d) {
        const float f = static_cast<float>((d + .5) * scale - .5);
        const int i = cvFloor(f);
        const float frac = !vertical && (i < 0 || i >= source-1) ? 0.f : f-i;
        taps[d] = {std::clamp(i,0,source-1), std::clamp(i+1,0,source-1),
                   cvRound((1.f-frac)*2048), cvRound(frac*2048)};
    }
    return taps;
}

inline uint8_t linear(int p00, int p01, int p10, int p11, const Pair& x, const Pair& y) {
    const int upper = (p00*x.a + p01*x.b) >> 4;
    const int lower = (p10*x.a + p11*x.b) >> 4;
    return static_cast<uint8_t>(((upper*y.a >> 16) + (lower*y.b >> 16) + 2) >> 2);
}

// A search square can be much larger than the frame. Keep memory and work
// proportional to the model input even when most of the square is padding.
inline cv::Mat search_patch(const cv::Mat& im, cv::Rect region, int side, cv::Scalar border) {
    CV_Assert(im.type() == CV_8UC3 && region.width == region.height && region.width > 0 && side > 0);
    const auto visible = region & cv::Rect(0,0,im.cols,im.rows);
    CV_Assert(!visible.empty());
    if (region == visible || region.width <= side || region.width == 2 * side) {
        cv::Mat patch = im(visible);
        if (region != visible) {
            cv::Mat padded;
            cv::copyMakeBorder(patch, padded, visible.y-region.y,
                region.br().y-visible.br().y, visible.x-region.x, region.br().x-visible.br().x,
                cv::BORDER_CONSTANT | cv::BORDER_ISOLATED, border);
            patch = padded;
        }
        if (region.width == side) return patch;
        cv::Mat out;
        cv::resize(patch, out, cv::Size(side, side), 0., 0., cv::INTER_LINEAR);
        return out;
    }

    auto taps = axis(region.width, side, false);
    cv::Mat out(side, side, CV_8UC3, border);
    const auto fill = out.at<cv::Vec3b>(0,0);
    int first = 0, end = side;
    while (first < end && region.x + taps[first].hi < 0) ++first;
    while (end > first && region.x + taps[end-1].lo >= im.cols) --end;
    for (int dy = 0; dy < side; ++dy) {
        const auto& y = taps[dy];
        const int iy = region.y + y.lo, jy = region.y + y.hi;
        if (jy < 0 || iy >= im.rows) continue;
        auto* dst = out.ptr<uint8_t>(dy);
        const auto* row0 = iy >= 0 ? im.ptr<uint8_t>(iy) : nullptr;
        const auto* row1 = jy < im.rows ? im.ptr<uint8_t>(jy) : nullptr;
        for (int dx = first; dx < end; ++dx) {
            const auto& x = taps[dx];
            const int ix = region.x + x.lo, jx = region.x + x.hi;
            const auto* p00 = row0 && ix >= 0 ? row0 + ix*3 : fill.val;
            const auto* p01 = row0 && jx < im.cols ? row0 + jx*3 : fill.val;
            const auto* p10 = row1 && ix >= 0 ? row1 + ix*3 : fill.val;
            const auto* p11 = row1 && jx < im.cols ? row1 + jx*3 : fill.val;
            for (int c = 0; c < 3; ++c)
                dst[3*dx+c] = linear(p00[c], p01[c], p10[c], p11[c], x, y);
        }
    }
    return out;
}

// For a large OCR quadrilateral only four samples of the rectified image
// contribute to each final pixel. Evaluate just those points, retaining
// separate perspective and resize rounding, including BORDER_REPLICATE.
inline bool sparse_warp(const cv::Mat& src, const cv::Mat& transform,
                        cv::Size crop, cv::Mat& dst) {
    const int w = dst.cols, h = dst.rows;
    if (w <= 0 || h <= 0 || w > 4096 || h > 4096 || src.type()!=CV_8UC3 ||
        crop.width < 2*w || crop.height < 2*h || crop.height < 16 ||
        int64_t(crop.width)*crop.height <= int64_t(9)*w*h ||
        src.cols >= 32767 || src.rows >= 32767) return false;
    cv::Mat inverse;
    if (!cv::invert(transform, inverse)) return false;
    const double* m = inverse.ptr<double>();
    const auto xt = axis(crop.width, w, false);
    const auto yt = axis(crop.height, h, true);
    cv::Mat coords(2*h, 2*w, CV_16SC2), weights(2*h, 2*w, CV_16U);
    constexpr int unit = cv::INTER_TAB_SIZE;
    for (int row=0; row < 2*h; ++row) {
        const int y = (row & 1) ? yt[row/2].hi : yt[row/2].lo;
        auto* xy = coords.ptr<cv::Vec2s>(row);
        auto* alpha = weights.ptr<uint16_t>(row);
        int tile = -1;
        double x0=0, y0=0, z0=0;
        for (int col=0; col < 2*w; ++col) {
            const int x = (col & 1) ? xt[col/2].hi : xt[col/2].lo;
            // Accumulate in the same 64-column tiles as RV1106 OpenCV
            // to keep projected coordinates on the correct side of ties.
            if (tile != (x & ~63)) {
                tile = x & ~63;
                x0 = (m[0]*tile + m[1]*y) + m[2];
                y0 = (m[3]*tile + m[4]*y) + m[5];
                z0 = (m[6]*tile + m[7]*y) + m[8];
            }
            const int dx = x-tile;
            const double denom = z0 + m[6]*dx;
            if (denom == 0) return false;
            const double inv = unit / denom;
            const double u = (x0 + m[0]*dx)*inv, v = (y0 + m[3]*dx)*inv;
            if (!(std::abs(u) < 32767*unit && std::abs(v) < 32767*unit)) return false;
            const int qx=cvRound(u), qy=cvRound(v);
            xy[col] = {short(qx >> cv::INTER_BITS), short(qy >> cv::INTER_BITS)};
            alpha[col] = (qy & (unit-1))*unit + (qx & (unit-1));
        }
    }
    cv::Mat taps;
    cv::remap(src, taps, coords, weights, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    for (int y=0; y<h; ++y) {
        const auto* a=taps.ptr<uint8_t>(y*2);
        const auto* b=taps.ptr<uint8_t>(y*2+1);
        auto* out=dst.ptr<uint8_t>(y);
        for (int x=0; x<w; ++x) {
            for (int c=0; c<3; ++c) {
                const int k = 6*x+c;
                out[3*x+c] = linear(a[k],a[k+3],b[k],b[k+3],xt[x],yt[y]);
            }
        }
    }
    return true;
}
} // namespace visiong::npu::sampling
