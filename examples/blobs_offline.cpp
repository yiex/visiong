// SPDX-License-Identifier: LGPL-3.0-or-later
// Locate a bright rectangle in a CPU buffer without a camera.
// 在普通内存中定位亮色矩形，无需摄像头。
#include <visiong/common/pixel_format.h>
#include <visiong/core/ImageBuffer.h>

#include <algorithm>
#include <cstdio>
#include <tuple>
#include <utility>
#include <vector>

int main() {
    constexpr int width = 160;
    constexpr int height = 120;
    std::vector<unsigned char> pixels(width * height, 0);
    for (int y = 30; y < 70; ++y) {
        std::fill_n(pixels.begin() + y * width + 50, 24, 255);
    }

    ImageBuffer image(width, height, visiong::kGray8Format, std::move(pixels));
    const std::vector<std::tuple<int, int>> thresholds{{200, 255}};
    const auto blobs = image.find_blobs(thresholds, false, {0, 0, 0, 0}, 1, 1);
    for (const auto& blob : blobs) {
        std::printf("rect (%d, %d, %d, %d) center (%d, %d) pixels %d\n",
                    blob.x, blob.y, blob.w, blob.h, blob.cx, blob.cy, blob.pixels);
    }
    if (blobs.size() != 1) return 1;
    const auto& box = blobs.front();
    return box.x == 50 && box.y == 30 && box.w == 24 && box.h == 40 ? 0 : 1;
}
