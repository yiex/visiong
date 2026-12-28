// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "visiong/core/ImageBuffer.h"
#include "visiong/core/BufferStateMachine.h"
#include "visiong/common/pixel_format.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

namespace visiong {

// The dedicated stream exists only for a host-initiated media run. Neither
// user stdin nor DisplayUSB shares this socket. One VGR1 grants one frame.
struct MediaReader {
    struct Request { uint32_t magic, width, height, format; };
    struct Header {
        uint32_t magic, index, bytes, width, height, format;
        uint64_t timestamp_us;
    };
    static_assert(sizeof(Request)==16 && sizeof(Header)==32);
    using Result = std::tuple<ImageBuffer,uint32_t,uint64_t>;
    static bool valid(uint32_t w, uint32_t h, uint32_t fmt) {
        return w>=2 && h>=2 && w<=4096 && h<=4096 && w*h<=2073600 &&
               (fmt>2 || ((w|h)&1)==0);
    }

    static bool receive_header(int fd, Header& h) {
        size_t pos = 0;
        while (pos < sizeof(h)) {
            const auto n = recv(fd, reinterpret_cast<char*>(&h)+pos, sizeof(h)-pos, 0);
            if (!n && !pos) return false;
            if (n<=0) throw std::runtime_error("[Media] Interrupted frame header");
            pos += size_t(n);
        }
        return true;
    }

    // Scatter compact rows into the aligned DMA pitch. This also works with
    // short socket reads that end between two pixels or in the chroma plane.
    static void receive_rows(int fd, uint8_t* data, int width, int pitch, int rows) {
        if (width == pitch) { width = pitch = width*rows; rows = 1; }
        int col = 0;
        while (rows) {
            iovec vec[64];
            const int count = std::min(rows,64);
            vec[0] = {data+col,size_t(width-col)};
            for (int i=1; i<count; ++i) vec[i] = {data+pitch*i,size_t(width)};
            const auto n = readv(fd,vec,count);
            if (n<=0) throw std::runtime_error("[Media] Incomplete image from host");
            col += int(n);
            const auto done = col/width;
            data += done*pitch;
            rows -= done;
            col %= width;
        }
    }

    static std::optional<Result> receive(int fd, uint32_t width, uint32_t height, uint32_t fmt) {
        static constexpr PIXEL_FORMAT_E types[] = {
            RK_FMT_YUV420SP, RK_FMT_YUV420SP_VU, RK_FMT_BGR888,
            RK_FMT_RGB888, kGray8Format, RK_FMT_RGB565
        };
        static constexpr int bpp[] = {1,1,3,3,1,2};
        if (fmt < 1 || fmt > 6 || ((width || height) && !valid(width,height,fmt)))
            throw std::invalid_argument("[Media] Invalid requested format or dimensions");
        Request req{0x31524756,width,height,fmt};
        const auto sent = send(fd,&req,sizeof(req),MSG_NOSIGNAL);
        if (sent<0 && (errno==EPIPE || errno==ECONNRESET)) return {};
        if (sent!=sizeof(req)) throw std::runtime_error("[Media] Cannot request a frame");
        Header h{};
        if (!receive_header(fd,h)) return {};
        if (h.magic!=0x31494756 || h.format!=fmt || !valid(h.width,h.height,fmt))
            throw std::runtime_error("[Media] Invalid VGI1 frame");
        const int pixel = bpp[fmt-1], rows = fmt<=2 ? int(h.height*3/2) : int(h.height);
        if (h.bytes!=pixel*h.width*rows)
            throw std::runtime_error("[Media] Invalid VGI1 payload length");

        auto image = allocate(h.width,h.height,types[fmt-1],h.bytes);
        bufstate::prepare_cpu_write(image,bufstate::AccessIntent::Overwrite);
        receive_rows(fd,static_cast<uint8_t*>(image.get_data()),h.width*pixel,image.w_stride*pixel,rows);
        bufstate::mark_cpu_write(image);
        if (fmt<=2) image.set_yuv_full_range(false);
        return Result{std::move(image),h.index,h.timestamp_us};
    }

private:
    static ImageBuffer allocate(int w,int h,PIXEL_FORMAT_E fmt,size_t bytes) {
        // Headless QEMU test environments and older boards lack the DMA heap.
        static const bool dma = access("/dev/rk_dma_heap/rk-dma-heap-cma",F_OK)==0 ||
                                access("/dev/dma_heap/system",F_OK)==0;
        if (dma) return ImageBuffer::allocate_dma(w,h,fmt,true);
        return ImageBuffer(w,h,fmt,std::vector<unsigned char>(bytes));
    }
};

}  // namespace visiong
