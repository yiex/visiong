// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "core/internal/pixel_layout.h"
#include "core/internal/rga_utils.h"
#include "visiong/core/BufferStateMachine.h"
#include "visiong/core/ImageBuffer.h"

namespace visiong {

// Camera and RGA buffers have native shared owners. Retain their lease across
// a worker handoff. Never leave a foreign Python owner on a native worker:
// its destructor could require the GIL while Python waits for us to join.
struct QueuedFrame {
    ImageBuffer image;
    bool copied;

    explicit QueuedFrame(const ImageBuffer& input, bool copy)
        : copied(copy || !input.is_zero_copy() || input.get_dma_fd() < 0) {
        if (!copied) {
            image = input;
            return;
        }
        const int bits = get_bpp_for_format(input.format);
        const PixelLayout src(input.width, input.height, bits, input.w_stride, input.h_stride, input.get_size());
        const PixelLayout dst(input.width, input.height, bits, input.width, input.height);
        bufstate::prepare_cpu_read(input);
        std::vector<unsigned char> bytes(dst.compact_bytes);
        copy_pixels(bytes.data(), dst, input.get_data(), src);
        image = ImageBuffer(input.width, input.height, input.format, std::move(bytes));
    }
};

} // namespace visiong
