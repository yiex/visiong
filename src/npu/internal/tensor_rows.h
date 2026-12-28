// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace visiong {

// Source bytes are compact, destination bytes may have row and plane padding.
// Assigning into the final tensor avoids a frame-sized temporary allocation.
struct TensorRows {
    size_t row, pitch, rows, plane_pitch, planes, packed, capacity;

    static size_t product(size_t a, size_t b) {
        if (!b || !a || a > std::numeric_limits<size_t>::max() / b)
            throw std::length_error("Invalid tensor shape");
        return a * b;
    }

    static TensorRows flat(size_t bytes) { return {bytes, bytes, 1, bytes, 1, bytes, bytes}; }

    static TensorRows image(size_t width, size_t height, size_t stride, size_t virtual_height,
                            size_t pixel_bytes, size_t planes, size_t capacity) {
        if (stride < width || virtual_height < height)
            throw std::invalid_argument("Tensor pitch is shorter than its active dimensions");
        const size_t row = product(width, pixel_bytes);
        const size_t pitch = product(stride, pixel_bytes);
        const size_t plane_pitch = product(virtual_height, pitch);
        if (product(planes, plane_pitch) > capacity)
            throw std::length_error("Tensor layout exceeds backing memory");
        return {row, pitch, height, plane_pitch, planes, product(planes, product(row, height)), capacity};
    }

    template<class Writer>
    void write(void* destination, size_t bytes, bool zero_pad, Writer convert) const {
        if (bytes > packed || !destination)
            throw std::invalid_argument("Tensor destination is too small");
        auto* out = static_cast<uint8_t*>(destination);
        if (row == pitch && row * rows == plane_pitch) {
            if (bytes) convert(out, 0, bytes);
            if (zero_pad && bytes < capacity) std::memset(out + bytes, 0, capacity - bytes);
            return;
        }
        size_t offset = 0;
        for (size_t p = 0; p < planes; ++p) {
            auto* base = out + p * plane_pitch;
            for (size_t y = 0; y < rows; ++y) {
                const size_t count = std::min(row, bytes - offset);
                if (count) convert(base + y * pitch, offset, count);
                if (zero_pad && count < pitch) std::memset(base + y * pitch + count, 0, pitch - count);
                offset += count;
                if (!zero_pad && offset == bytes) return;
            }
            if (zero_pad && rows * pitch < plane_pitch)
                std::memset(base + rows * pitch, 0, plane_pitch - rows * pitch);
        }
        const size_t used = planes * plane_pitch;
        if (zero_pad && used < capacity) std::memset(out + used, 0, capacity - used);
    }
};

} // namespace visiong
