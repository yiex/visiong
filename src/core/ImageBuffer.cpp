// SPDX-License-Identifier: LGPL-3.0-or-later
#include "visiong/core/ImageBuffer.h"

#include "visiong/core/BufferStateMachine.h"
#include "visiong/core/RgaHelper.h"

#include "rk_mpi_mb.h"
#include "rk_mpi_mmz.h"
#include "core/internal/pixel_layout.h"
#include "core/internal/rga_utils.h"
#include "core/internal/runtime_init.h"

#include <limits>

#include <utility>

namespace {

// Construct from RK MPI MB_BLK (zero-copy); release via shared_ptr deleter. / Construct from RK MPI MB_BLK (零拷贝); release via shared_ptr deleter.
struct MbBlkReleaser {
    MB_BLK blk;
    std::shared_ptr<void> pool;
    void operator()(void*) const {
        if (blk != MB_INVALID_HANDLE)
            RK_MPI_MB_ReleaseMB(blk);
    }
};

}  // namespace

ImageBuffer::ImageBuffer()
    : m_mb_blk_handle_sptr(nullptr), m_dma_buf_sptr(nullptr), m_vir_addr(nullptr), m_size(0), m_user_data(),
      m_is_zero_copy(false), m_external_keep_alive(nullptr), m_mb_blk(MB_INVALID_HANDLE), m_dma_fd(-1),
      m_cached_bgr(nullptr), m_cached_gray(nullptr), width(0), height(0), w_stride(0), h_stride(0),
      format(RK_FMT_BUTT) {}

ImageBuffer::ImageBuffer(int w, int h, PIXEL_FORMAT_E fmt, std::vector<unsigned char>&& data)
    : m_mb_blk_handle_sptr(nullptr), m_dma_buf_sptr(nullptr), m_vir_addr(nullptr), m_size(data.size()),
      m_user_data(std::move(data)), m_is_zero_copy(false), m_external_keep_alive(nullptr),
      m_mb_blk(MB_INVALID_HANDLE), m_dma_fd(-1), m_cached_bgr(nullptr), m_cached_gray(nullptr), width(w),
      height(h), w_stride(w), h_stride(h), format(fmt) {}

ImageBuffer::ImageBuffer(int w, int h, PIXEL_FORMAT_E fmt, void* ptr, size_t size,
                         std::shared_ptr<void> keep_alive)
    : m_mb_blk_handle_sptr(nullptr), m_dma_buf_sptr(nullptr), m_vir_addr(ptr), m_size(size), m_user_data(),
      m_is_zero_copy(true), m_external_keep_alive(std::move(keep_alive)), m_mb_blk(MB_INVALID_HANDLE),
      m_dma_fd(-1), m_cached_bgr(nullptr), m_cached_gray(nullptr), width(w), height(h), w_stride(w),
      h_stride(h), format(fmt) {}

ImageBuffer::ImageBuffer(int w, int h, PIXEL_FORMAT_E fmt, MB_BLK mb_blk)
    : ImageBuffer(w, h, fmt, mb_blk, {}) {}

ImageBuffer::ImageBuffer(int w, int h, PIXEL_FORMAT_E fmt, MB_BLK mb_blk, std::shared_ptr<void> pool)
    : m_mb_blk_handle_sptr(nullptr), m_dma_buf_sptr(nullptr), m_vir_addr(nullptr), m_size(0), m_user_data(),
      m_is_zero_copy(true), m_external_keep_alive(nullptr), m_mb_blk(mb_blk), m_dma_fd(-1),
      m_cached_bgr(nullptr), m_cached_gray(nullptr), width(w), height(h), w_stride(w), h_stride(h),
      format(fmt) {
    if (mb_blk != MB_INVALID_HANDLE) {
        m_vir_addr = RK_MPI_MB_Handle2VirAddr(mb_blk);
        m_size = RK_MPI_MB_GetSize(mb_blk);
        m_mb_blk_handle_sptr = std::shared_ptr<void>(nullptr, MbBlkReleaser{mb_blk, std::move(pool)});
        const int fd = RK_MPI_MB_Handle2Fd(mb_blk);
        if (fd >= 0) {
            m_dma_fd = fd;
            visiong::bufstate::adopt_dma(*this,
                                         visiong::bufstate::BufferOwner::External,
                                         visiong::bufstate::CacheDomain::Unknown);
        }
    }
}

ImageBuffer::ImageBuffer(int w, int h, PIXEL_FORMAT_E fmt, std::shared_ptr<RgaDmaBuffer> dma_buf)
    : m_mb_blk_handle_sptr(nullptr), m_dma_buf_sptr(std::move(dma_buf)), m_vir_addr(nullptr), m_size(0),
      m_user_data(), m_is_zero_copy(true), m_external_keep_alive(nullptr), m_mb_blk(MB_INVALID_HANDLE),
      m_dma_fd(-1), m_cached_bgr(nullptr), m_cached_gray(nullptr), width(w), height(h), w_stride(0),
      h_stride(0), format(fmt) {
    if (m_dma_buf_sptr) {
        m_vir_addr = m_dma_buf_sptr->get_vir_addr();
        m_size = m_dma_buf_sptr->get_size();
        m_dma_fd = m_dma_buf_sptr->get_fd();
        w_stride = m_dma_buf_sptr->get_wstride();
        h_stride = m_dma_buf_sptr->get_hstride();
        if (m_dma_fd >= 0) {
            visiong::bufstate::adopt_dma(*this,
                                         visiong::bufstate::BufferOwner::External,
                                         visiong::bufstate::CacheDomain::Unknown);
        }
    }
}

ImageBuffer ImageBuffer::allocate_dma(int w, int h, PIXEL_FORMAT_E fmt, bool cached) {
    if (w < 1 || w > std::numeric_limits<int>::max() - 15 || h < 1)
        throw std::invalid_argument("Invalid DMA image dimensions");
    const int stride = (w + 15) & ~15;
    const visiong::PixelLayout layout(stride, h, get_bpp_for_format(fmt), stride, h,
                                       std::numeric_limits<int>::max());
    if (!visiong_init_sys_if_needed())
        throw std::runtime_error("Cannot initialize RK MPI for DMA images");
    MB_BLK blk = MB_INVALID_HANDLE;
    const auto flags = RK_MMZ_ALLOC_TYPE_CMA | (cached ? RK_MMZ_ALLOC_CACHEABLE : RK_MMZ_ALLOC_UNCACHEABLE);
    if (RK_MPI_MMZ_Alloc(&blk, layout.compact_bytes, flags) != RK_SUCCESS || blk == MB_INVALID_HANDLE)
        throw std::runtime_error("Unable to allocate DMA image");
    ImageBuffer out;
    // MMZ blocks are not camera/pool blocks. Pair this allocation with MMZ_Free.
    out.m_mb_blk_handle_sptr = std::shared_ptr<void>(blk, [](void* p) { RK_MPI_MMZ_Free(p); });
    out.m_vir_addr = RK_MPI_MB_Handle2VirAddr(blk);
    out.m_dma_fd = RK_MPI_MB_Handle2Fd(blk);
    if (!out.m_vir_addr || out.m_dma_fd < 0 || RK_MPI_MB_GetSize(blk) < layout.compact_bytes)
        throw std::runtime_error("Invalid MMZ image mapping");
    out.m_mb_blk = blk;
    out.m_is_zero_copy = true;
    out.m_size = layout.compact_bytes;
    out.width = w;
    out.w_stride = stride;
    out.height = out.h_stride = h;
    out.format = fmt;
    visiong::bufstate::adopt_dma(out, visiong::bufstate::BufferOwner::External,
                                 visiong::bufstate::CacheDomain::Unknown);
    return out;
}

void ImageBuffer::make_overlay_writable() {
    if (!is_valid()) throw std::invalid_argument("Overlay needs a valid image");
    // An exported CPU view moves the original vector into a shared owner.
    if (!is_zero_copy()) {
        if (m_external_keep_alive.use_count() > 1) *this = copy();
        return;
    }
    // Cache owner changes on every read (including RGA preprocessing). It
    // does not determine exclusivity. A native lease is held by each NumPy
    // view and by every queued frame until the worker is finished.
    const bool sole_mb = is_dma() && m_mb_blk != MB_INVALID_HANDLE &&
                         m_mb_blk_handle_sptr.use_count() == 1 && !m_external_keep_alive;
    if (sole_mb || has_exclusive_rga_storage()) return;
    if (is_dma() && width >= 16 && height >= 2) {
        try {
            *this = transform(width,height,format);
            return;
        } catch (const std::runtime_error&) {
            // Unsupported alignment or a temporary shortage of DMA buffers.
        }
    }
    *this = copy();
}

ImageBuffer ImageBuffer::to_dma() const {
    if (!is_valid()) throw std::invalid_argument("to_dma requires a valid image");
    if (is_dma()) return *this;
    const int bits = get_bpp_for_format(format);
    const visiong::PixelLayout src(width, height, bits, w_stride, h_stride, get_size());
    auto out = allocate_dma(width, height, format, true);
    out.m_full_range = m_full_range;
    const visiong::PixelLayout dst(width, height, bits, out.w_stride, out.h_stride, out.get_size());
    visiong::bufstate::prepare_cpu_read(*this);
    visiong::bufstate::prepare_cpu_write(out, visiong::bufstate::AccessIntent::Overwrite);
    visiong::copy_pixels(out.get_data(), dst, get_data(), src);
    visiong::bufstate::mark_cpu_write(out);
    return out;
}

void ImageBuffer::set_yuv_full_range(bool full) {
    if (format != RK_FMT_YUV420SP && format != RK_FMT_YUV420SP_VU)
        throw std::invalid_argument("YUV range metadata requires NV12 or NV21.");
    if (m_full_range != full) {
        invalidate_conversions();
        m_full_range = full;
    }
}

ImageBuffer::~ImageBuffer() {}

ImageBuffer::ImageBuffer(const ImageBuffer& other)
    : m_mb_blk_handle_sptr(other.m_mb_blk_handle_sptr), m_dma_buf_sptr(other.m_dma_buf_sptr),
      m_vir_addr(other.m_vir_addr), m_size(other.m_size), m_user_data(other.m_user_data),
      m_is_zero_copy(other.m_is_zero_copy), m_full_range(other.m_full_range),
      m_external_keep_alive(other.m_external_keep_alive),
      m_mb_blk(other.m_mb_blk), m_dma_fd(other.m_dma_fd), m_cached_bgr(nullptr), m_cached_gray(nullptr),
      width(other.width), height(other.height), w_stride(other.w_stride), h_stride(other.h_stride),
      format(other.format) {
    if (!other.m_is_zero_copy && other.m_external_keep_alive) {
        const auto* src = static_cast<const unsigned char*>(other.get_data());
        m_user_data.assign(src, src + m_size);
        m_external_keep_alive.reset();
    }
}

ImageBuffer& ImageBuffer::operator=(const ImageBuffer& other) {
    if (this != &other) *this = ImageBuffer(other);
    return *this;
}

ImageBuffer::ImageBuffer(ImageBuffer&& other) noexcept
    : m_mb_blk_handle_sptr(std::move(other.m_mb_blk_handle_sptr)),
      m_dma_buf_sptr(std::move(other.m_dma_buf_sptr)), m_vir_addr(other.m_vir_addr), m_size(other.m_size),
      m_user_data(std::move(other.m_user_data)), m_is_zero_copy(other.m_is_zero_copy),
      m_full_range(other.m_full_range),
      m_external_keep_alive(std::move(other.m_external_keep_alive)), m_mb_blk(other.m_mb_blk),
      m_dma_fd(other.m_dma_fd), m_cached_bgr(std::move(other.m_cached_bgr)),
      m_cached_gray(std::move(other.m_cached_gray)), width(other.width), height(other.height),
      w_stride(other.w_stride), h_stride(other.h_stride), format(other.format) {
    other.width = 0;
    other.height = 0;
    other.m_vir_addr = nullptr;
    other.m_size = 0;
    other.m_external_keep_alive.reset();
    other.m_mb_blk = MB_INVALID_HANDLE;
    other.m_dma_fd = -1;
}

ImageBuffer& ImageBuffer::operator=(ImageBuffer&& other) noexcept {
    if (this != &other) {
        m_mb_blk_handle_sptr = std::move(other.m_mb_blk_handle_sptr);
        m_dma_buf_sptr = std::move(other.m_dma_buf_sptr);
        m_vir_addr = other.m_vir_addr;
        m_size = other.m_size;
        m_user_data = std::move(other.m_user_data);
        m_is_zero_copy = other.m_is_zero_copy;
        m_full_range = other.m_full_range;
        m_external_keep_alive = std::move(other.m_external_keep_alive);
        m_mb_blk = other.m_mb_blk;
        m_dma_fd = other.m_dma_fd;
        width = other.width;
        height = other.height;
        w_stride = other.w_stride;
        h_stride = other.h_stride;
        format = other.format;
        m_cached_bgr = std::move(other.m_cached_bgr);
        m_cached_gray = std::move(other.m_cached_gray);
        other.width = 0;
        other.height = 0;
        other.m_vir_addr = nullptr;
        other.m_size = 0;
        other.m_external_keep_alive.reset();
        other.m_mb_blk = MB_INVALID_HANDLE;
        other.m_dma_fd = -1;
    }
    return *this;
}

std::shared_ptr<void> ImageBuffer::retain_storage() const {
    if (!is_valid()) return {};
    if (m_mb_blk != MB_INVALID_HANDLE)
        return std::shared_ptr<void>(m_mb_blk_handle_sptr, m_vir_addr);
    if (m_dma_buf_sptr)
        return std::shared_ptr<void>(m_dma_buf_sptr, m_vir_addr);
    if (m_is_zero_copy)
        return std::shared_ptr<void>(m_external_keep_alive, m_vir_addr);
    if (!m_external_keep_alive) {
        // Transferring a vector to a shared owner keeps its allocation and
        // addresses. Only CPU buffers exported as views pay for this owner.
        auto pinned = std::make_shared<std::vector<unsigned char>>(std::move(m_user_data));
        m_external_keep_alive = std::shared_ptr<void>(pinned, pinned->data());
    }
    return m_external_keep_alive;
}

const void* ImageBuffer::get_data() const {
    if (m_is_zero_copy) return m_vir_addr;
    return m_external_keep_alive ? m_external_keep_alive.get() : m_user_data.data();
}
void* ImageBuffer::get_data() {
    return const_cast<void*>(static_cast<const ImageBuffer&>(*this).get_data());
}
size_t ImageBuffer::get_size() const {
    return m_size;
}
bool ImageBuffer::is_valid() const {
    if (width <= 0 || height <= 0) {
        return false;
    }
    if (m_size <= 0) {
        return false;
    }
    return (m_is_zero_copy || m_external_keep_alive || !m_user_data.empty()) && get_data() != nullptr;
}

