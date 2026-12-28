// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include "visiong/core/ImageBuffer.h"
#include "visiong/core/RgaHelper.h"

namespace visiong {

// Scoped borrow. An imported MB does not transfer ownership of the source frame.
// The ImageBuffer must remain alive through the synchronous RGA operation.
struct RgaSource {
    std::shared_ptr<RgaDmaBuffer> current;
    bool uploaded;
    explicit RgaSource(const ImageBuffer& image, std::shared_ptr<RgaDmaBuffer>* cache = nullptr)
        : current(image.rga_input(cache)), uploaded(image.get_dma_fd() < 0) {}
};

} // namespace visiong
