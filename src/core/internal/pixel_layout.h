// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace visiong {

// A 12-bit format here is NV12/NV21. Its two planes have byte-wide rows,
// never width*1.5 rows. In particular the UV offset uses the *virtual* height.
struct PixelLayout {
    size_t row_bytes;
    size_t pitch;
    size_t rows;
    size_t chroma_rows;
    size_t chroma_offset;
    size_t required_bytes;
    size_t compact_bytes;

    PixelLayout(int width, int height, int bits, int stride, int virtual_height,
                size_t capacity = std::numeric_limits<size_t>::max()) {
        const bool semi = bits == 12;
        if (width < 1 || height < 1 || stride < width || virtual_height < height ||
            (semi && ((width | height | stride | virtual_height) & 1)) ||
            (!semi && (bits <= 0 || bits > 64 || bits % 8)))
            throw std::invalid_argument("Invalid image dimensions, pitch or pixel format");
        const uint64_t pixel = semi ? 1 : bits / 8;
        const uint64_t bytes = uint64_t(width) * pixel;
        const uint64_t step = uint64_t(stride) * pixel;
        const uint64_t uv = semi ? uint64_t(stride) * virtual_height : 0;
        const uint64_t last_row = semi ? height / 2 - 1 : height - 1;
        if (step > std::numeric_limits<int>::max() || uv + last_row * step + bytes > capacity)
            throw std::length_error("Image exceeds its backing allocation");
        row_bytes = static_cast<size_t>(bytes);
        pitch = static_cast<size_t>(step);
        rows = height;
        chroma_rows = semi ? height / 2 : 0;
        chroma_offset = static_cast<size_t>(uv);
        required_bytes = static_cast<size_t>(uv + last_row * step + bytes);
        compact_bytes = (rows + chroma_rows) * row_bytes;
    }

    bool compact() const { return pitch == row_bytes && required_bytes == compact_bytes; }
};

inline void copy_pixels(void* destination, const PixelLayout& out,
                        const void* source, const PixelLayout& in) {
    if (!destination || !source || in.row_bytes != out.row_bytes || in.rows != out.rows ||
        in.chroma_rows != out.chroma_rows)
        throw std::invalid_argument("Incompatible pixel layouts");
    auto* dst = static_cast<uint8_t*>(destination);
    const auto* src = static_cast<const uint8_t*>(source);
    if (in.compact() && out.compact()) {
        std::memcpy(dst, src, in.compact_bytes);
        return;
    }
    for (size_t i = 0; i < in.rows; ++i)
        std::memcpy(dst + i * out.pitch, src + i * in.pitch, in.row_bytes);
    for (size_t i = 0; i < in.chroma_rows; ++i)
        std::memcpy(dst + out.chroma_offset + i * out.pitch,
                    src + in.chroma_offset + i * in.pitch, in.row_bytes);
}

}  // namespace visiong
