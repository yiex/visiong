// SPDX-License-Identifier: LGPL-3.0-or-later

#include "modules/internal/mpp_encoder_backend.h"

#include "visiong/core/BufferStateMachine.h"
#include "visiong/core/ImageBuffer.h"
#include "core/internal/logger.h"
#include "core/internal/rga_utils.h"
#include "core/internal/pixel_layout.h"
#include "visiong/common/pixel_format.h"
#include "modules/internal/mpp_utils.h"

#define MODULE_TAG "visiong_mpp_backend"
#include "rockchip/mpp_buffer.h"
#include "rockchip/mpp_frame.h"
#include "rockchip/mpp_meta.h"
#include "rockchip/mpp_packet.h"
#include "rockchip/rk_mpi.h"
#include "rockchip/rk_venc_cfg.h"
#include "rockchip/rk_venc_rc.h"

#include "rk_mpi_mb.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <thread>
#include <vector>

bool extract_codec_data_from_annexb(const std::vector<unsigned char>& data,
                                    MppCodec codec,
                                    std::vector<unsigned char>& out_codec,
                                    bool& out_keyframe);

namespace visiong::mpp {
namespace {

int align_up(int value, int alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

using PFN_mpp_create_ext = MPP_RET (*)(MppCtx* ctx, MppApi** mpi, int flags);
using PFN_mpp_frame_set_jpege_chan_id = void (*)(MppFrame frame, RK_S32 chan_id);

struct MppPackInfo {
    RK_U32 flag;
    RK_U32 temporal_id;
    RK_U32 packet_offset;
    RK_U32 packet_len;
};

struct MppPacketExt {
    RK_U64 u64priv_data;
    RK_U64 u64packet_addr;
    RK_U32 len;
    RK_U32 buf_size;
    RK_U64 u64pts;
    RK_U64 u64dts;
    RK_U32 flag;
    RK_U32 temporal_id;
    RK_U32 offset;
    RK_U32 data_num;
    MppPackInfo packet[8];
};

struct MppApiExt {
    RK_U32 size;
    RK_U32 version;
    MPP_RET (*decode)(MppCtx ctx, MppPacket packet, MppFrame* frame);
    MPP_RET (*decode_put_packet)(MppCtx ctx, MppPacket packet);
    MPP_RET (*decode_get_frame)(MppCtx ctx, MppFrame* frame);
    MPP_RET (*encode)(MppCtx ctx, MppFrame frame, MppPacket* packet);
    MPP_RET (*encode_put_frame)(MppCtx ctx, MppFrame frame);
    MPP_RET (*encode_get_packet)(MppCtx ctx, MppPacket* packet);
    MPP_RET (*isp)(MppCtx ctx, MppFrame dst, MppFrame src);
    MPP_RET (*isp_put_frame)(MppCtx ctx, MppFrame frame);
    MPP_RET (*isp_get_frame)(MppCtx ctx, MppFrame* frame);
    MPP_RET (*poll)(MppCtx ctx, MppPortType type, MppPollType timeout);
    MPP_RET (*dequeue)(MppCtx ctx, MppPortType type, MppTask* task);
    MPP_RET (*enqueue)(MppCtx ctx, MppPortType type, MppTask task);
    MPP_RET (*reset)(MppCtx ctx);
    MPP_RET (*control)(MppCtx ctx, MpiCmd cmd, MppParam param);
    MPP_RET (*encode_release_packet)(MppCtx ctx, MppPacket* packet);
    RK_U32 reserv[16];
};

struct VallocMb {
    int pool_id;
    int mpi_buf_id;
    int dma_buf_fd;
    int struct_size;
    int size;
    int flags;
    int paddr;
};

constexpr unsigned long kVallocIoctlMbGetFd = 0xc01c6101;

bool is_yuv420_format(PIXEL_FORMAT_E format) {
    return format == RK_FMT_YUV420SP || format == RK_FMT_YUV420SP_VU;
}

bool is_packed_rgb_format(PIXEL_FORMAT_E format) {
    return format == RK_FMT_RGB888 || format == RK_FMT_BGR888 || format == RK_FMT_RGB565 || format == RK_FMT_BGR565;
}

bool is_supported_input_format(MppCodec codec, PIXEL_FORMAT_E format) {
    switch (codec) {
        case MppCodec::H264:
        case MppCodec::H265:
            return is_yuv420_format(format);
        case MppCodec::JPEG:
            return is_yuv420_format(format) || is_packed_rgb_format(format);
    }
    return false;
}

MppCodingType to_mpp_codec(MppCodec codec) {
    switch (codec) {
        case MppCodec::H264:
            return MPP_VIDEO_CodingAVC;
        case MppCodec::H265:
            return MPP_VIDEO_CodingHEVC;
        case MppCodec::JPEG:
            return MPP_VIDEO_CodingMJPEG;
    }
    return MPP_VIDEO_CodingUnused;
}

MppFrameFormat to_mpp_format(PIXEL_FORMAT_E format) {
    switch (format) {
        case RK_FMT_YUV420SP_VU:
            return MPP_FMT_YUV420SP_VU;
        case RK_FMT_RGB888:
            return MPP_FMT_RGB888;
        case RK_FMT_BGR888:
            return MPP_FMT_BGR888;
        case RK_FMT_RGB565:
            return MPP_FMT_RGB565;
        case RK_FMT_BGR565:
            return MPP_FMT_BGR565;
        default:
            return MPP_FMT_YUV420SP;
    }
}

int mpp_hor_stride_for_format(int width, PIXEL_FORMAT_E format) {
    if (is_yuv420_format(format)) {
        return align_up(width, 16);
    }
    if (is_packed_rgb_format(format)) {
        return align_up(width, 8) * (get_bpp_for_format(format) / 8);
    }
    return 0;
}

int mpp_ver_stride_for_format(int height, PIXEL_FORMAT_E format) {
    return is_yuv420_format(format) ? align_up(height, 2) : height;
}

size_t mpp_buffer_size_for_format(int hor_stride, int ver_stride, PIXEL_FORMAT_E format) {
    const size_t aligned_hor = static_cast<size_t>(align_up(hor_stride, 64));
    const size_t aligned_ver = static_cast<size_t>(align_up(ver_stride, 64));
    if (is_yuv420_format(format)) {
        return aligned_hor * aligned_ver * 3 / 2;
    }
    if (is_packed_rgb_format(format)) {
        return aligned_hor * aligned_ver;
    }
    return 0;
}

int estimate_bitrate_bps(int width, int height, int fps, int quality) {
    struct Tier {
        int pixels;
        int low_kbps;
        int medium_kbps;
        int high_kbps;
        int ultra_kbps;
    };
    const Tier tiers[] = {
        {640 * 360, 300, 600, 900, 1200},
        {1280 * 720, 800, 1500, 2500, 3500},
        {1920 * 1080, 1500, 3000, 5000, 8000},
        {2560 * 1440, 2500, 5000, 8000, 12000},
        {3840 * 2160, 6000, 10000, 16000, 25000},
    };

    const int pixels = width * height;
    const Tier* tier = &tiers[0];
    for (const auto& item : tiers) {
        tier = &item;
        if (pixels <= item.pixels) {
            break;
        }
    }

    const int q = clamp_quality(quality);
    int kbps = tier->medium_kbps;
    if (q <= 35) {
        kbps = tier->low_kbps;
    } else if (q <= 60) {
        kbps = tier->medium_kbps;
    } else if (q <= 80) {
        kbps = tier->high_kbps;
    } else {
        kbps = tier->ultra_kbps;
    }

    const int use_fps = clamp_record_fps(fps);
    kbps = static_cast<int>(static_cast<double>(kbps) * use_fps / 30.0);
    return std::max(100, std::min(kbps, 200000)) * 1000;
}

}  // namespace

bool is_mpp_supported_config(const MppConfig& config) {
    const auto codec = static_cast<MppCodec>(config.codec);
    if (config.width <= 0 || config.height <= 0 || config.width > 8192 || config.height > 8192)
        return false;
    if (is_yuv420_format(config.format) && ((config.width | config.height) & 1)) return false;
    return is_supported_input_format(codec, config.format);
}

MppEncoderBackend::~MppEncoderBackend() {
    reset();
}

void MppEncoderBackend::reset() {
    if (cfg_) {
        mpp_enc_cfg_deinit(static_cast<MppEncCfg>(cfg_));
        cfg_ = nullptr;
    }
    if (input_buf_) {
        mpp_buffer_put(static_cast<MppBuffer>(input_buf_));
        input_buf_ = nullptr;
    }
    if (pkt_buf_) {
        mpp_buffer_put(static_cast<MppBuffer>(pkt_buf_));
        pkt_buf_ = nullptr;
    }
    if (buf_group_) {
        mpp_buffer_group_put(static_cast<MppBufferGroup>(buf_group_));
        buf_group_ = nullptr;
    }
    if (ctx_) {
        if (mpi_) {
            static_cast<MppApiExt*>(mpi_)->reset(static_cast<MppCtx>(ctx_));
        }
        mpp_destroy(static_cast<MppCtx>(ctx_));
        ctx_ = nullptr;
        mpi_ = nullptr;
    }
    if (valloc_fd_ >= 0) {
        ::close(valloc_fd_);
        valloc_fd_ = -1;
    }
    if (mpp_lib_) {
        dlclose(mpp_lib_);
        mpp_lib_ = nullptr;
    }
    set_jpege_chan_id_ = nullptr;
    config_ = MppConfig();
    hor_stride_ = 0;
    ver_stride_ = 0;
    configured_ = false;
    logged_failure_ = false;
}

bool MppEncoderBackend::matches(const MppConfig& config) const {
    return configured_ &&
           config_.width == config.width &&
           config_.height == config.height &&
           config_.format == config.format &&
           config_.codec == config.codec &&
           config_.quality == config.quality &&
           config_.fps == config.fps &&
           config_.rc_mode == config.rc_mode;
}

bool MppEncoderBackend::configure(const MppConfig& config) {
    if (matches(config)) {
        return true;
    }
    reset();
    if (!is_mpp_supported_config(config)) {
        return false;
    }
    if (!initMpp(config)) {
        reset();
        return false;
    }
    config_ = config;
    configured_ = true;
    return true;
}

bool MppEncoderBackend::initMpp(const MppConfig& config) {
    const auto codec = static_cast<MppCodec>(config.codec);
    hor_stride_ = mpp_hor_stride_for_format(config.width, config.format);
    ver_stride_ = mpp_ver_stride_for_format(config.height, config.format);
    if (hor_stride_ <= 0 || ver_stride_ <= 0) {
        return false;
    }

    MppCtx ctx = nullptr;
    MppApi* mpi = nullptr;
    MppEncCfg cfg = nullptr;
    void* lib = dlopen("librockchip_mpp.so", RTLD_LOCAL | RTLD_NOW);
    if (!lib) lib = dlopen("librockchip_mpp.so.1", RTLD_LOCAL | RTLD_NOW);
    if (!lib) lib = dlopen("librockchip_mpp.so.0", RTLD_LOCAL | RTLD_NOW);
    if (!lib) lib = dlopen("/oem/usr/lib/librockchip_mpp.so", RTLD_LOCAL | RTLD_NOW);
    if (!lib) {
        return false;
    }
    auto mpp_create_ext = reinterpret_cast<PFN_mpp_create_ext>(dlsym(lib, "mpp_create_ext"));
    void* set_jpege_chan_id = dlsym(lib, "mpp_frame_set_jpege_chan_id");
    if (!mpp_create_ext) {
        dlclose(lib);
        return false;
    }
    const int valloc_fd = ::open("/dev/mpi/valloc", O_RDWR | O_CLOEXEC);
    if (valloc_fd < 0) {
        dlclose(lib);
        return false;
    }
    if (mpp_create_ext(&ctx, &mpi, 0) != MPP_OK || !ctx || !mpi) {
        ::close(valloc_fd);
        dlclose(lib);
        return false;
    }

    const MppCodingType coding = to_mpp_codec(codec);
    if (mpp_init(ctx, MPP_CTX_ENC, coding) != MPP_OK) {
        mpp_destroy(ctx);
        ::close(valloc_fd);
        dlclose(lib);
        return false;
    }
    if (mpp_enc_cfg_init(&cfg) != MPP_OK) {
        mpi->reset(ctx);
        mpp_destroy(ctx);
        ::close(valloc_fd);
        dlclose(lib);
        return false;
    }
    if (mpi->control(ctx, MPP_ENC_GET_CFG, cfg) != MPP_OK) {
        mpp_enc_cfg_deinit(cfg);
        mpi->reset(ctx);
        mpp_destroy(ctx);
        ::close(valloc_fd);
        dlclose(lib);
        return false;
    }

    mpp_enc_cfg_set_s32(cfg, "codec:type", coding);
    mpp_enc_cfg_set_s32(cfg, "prep:width", config.width);
    mpp_enc_cfg_set_s32(cfg, "prep:height", config.height);
    mpp_enc_cfg_set_s32(cfg, "prep:hor_stride", hor_stride_);
    mpp_enc_cfg_set_s32(cfg, "prep:ver_stride", ver_stride_);
    mpp_enc_cfg_set_s32(cfg, "prep:format", to_mpp_format(config.format));
    mpp_enc_cfg_set_s32(cfg, "prep:range", MPP_FRAME_RANGE_JPEG);

    if (coding == MPP_VIDEO_CodingMJPEG) {
        const int jpeg_q = clamp_quality(config.quality);
        mpp_enc_cfg_set_s32(cfg, "rc:mode", MPP_ENC_RC_MODE_FIXQP);
        mpp_enc_cfg_set_s32(cfg, "rc:fps_in_flex", 1);
        mpp_enc_cfg_set_s32(cfg, "rc:fps_in_num", 1);
        mpp_enc_cfg_set_s32(cfg, "rc:fps_out_flex", 1);
        mpp_enc_cfg_set_s32(cfg, "rc:fps_out_num", 1);
        mpp_enc_cfg_set_s32(cfg, "rc:gop", 1);
        mpp_enc_cfg_set_s32(cfg, "jpeg:q_factor", jpeg_q);
        mpp_enc_cfg_set_s32(cfg, "jpeg:qf_max", 99);
        mpp_enc_cfg_set_s32(cfg, "jpeg:qf_min", 10);
    } else {
        const int fps = clamp_record_fps(config.fps);
        const int bitrate = estimate_bitrate_bps(config.width, config.height, fps, config.quality);
        const int gop = std::min(std::max(fps * 2, 1), 60);
        const bool vbr = static_cast<MppRcMode>(config.rc_mode) == MppRcMode::VBR;

        mpp_enc_cfg_set_s32(cfg, "rc:mode", vbr ? MPP_ENC_RC_MODE_VBR : MPP_ENC_RC_MODE_CBR);
        mpp_enc_cfg_set_s32(cfg, "rc:fps_in_flex", 0);
        mpp_enc_cfg_set_s32(cfg, "rc:fps_in_num", fps);
        mpp_enc_cfg_set_s32(cfg, "rc:fps_out_flex", 0);
        mpp_enc_cfg_set_s32(cfg, "rc:fps_out_num", fps);
        mpp_enc_cfg_set_s32(cfg, "rc:gop", gop);
        mpp_enc_cfg_set_s32(cfg, "rc:bps_target", bitrate);
        mpp_enc_cfg_set_s32(cfg, "rc:bps_max", vbr ? bitrate * 3 / 2 : bitrate * 17 / 16);
        mpp_enc_cfg_set_s32(cfg, "rc:bps_min", vbr ? std::max(2000, bitrate * 7 / 10) : bitrate * 15 / 16);
        mpp_enc_cfg_set_s32(cfg, "rc:qp_init", -1);
        mpp_enc_cfg_set_s32(cfg, "rc:qp_max", 51);
        mpp_enc_cfg_set_s32(cfg, "rc:qp_min", 10);
        mpp_enc_cfg_set_s32(cfg, "rc:qp_max_i", 51);
        mpp_enc_cfg_set_s32(cfg, "rc:qp_min_i", 10);
        mpp_enc_cfg_set_s32(cfg, "rc:qp_ip", 2);

        if (coding == MPP_VIDEO_CodingAVC) {
            mpp_enc_cfg_set_s32(cfg, "h264:profile", 100);
            mpp_enc_cfg_set_s32(cfg, "h264:level", config.height > 720 ? 40 : 31);
            mpp_enc_cfg_set_s32(cfg, "h264:cabac_en", 1);
            mpp_enc_cfg_set_s32(cfg, "h264:cabac_idc", 0);
            mpp_enc_cfg_set_s32(cfg, "h264:trans8x8", 1);
        }
    }

    if (mpi->control(ctx, MPP_ENC_SET_CFG, cfg) != MPP_OK) {
        mpp_enc_cfg_deinit(cfg);
        mpi->reset(ctx);
        mpp_destroy(ctx);
        ::close(valloc_fd);
        dlclose(lib);
        return false;
    }

    if (coding != MPP_VIDEO_CodingMJPEG) {
        MppEncHeaderMode header_mode = MPP_ENC_HEADER_MODE_EACH_IDR;
        if (mpi->control(ctx, MPP_ENC_SET_HEADER_MODE, &header_mode) != MPP_OK) {
            mpp_enc_cfg_deinit(cfg);
            mpi->reset(ctx);
            mpp_destroy(ctx);
            ::close(valloc_fd);
            dlclose(lib);
            return false;
        }
    }

    ctx_ = ctx;
    mpi_ = mpi;
    cfg_ = cfg;
    const char* dma = std::getenv("VISIONG_MPP_DMA");
    import_enabled_ = !dma || std::strcmp(dma, "0") != 0;
    mpp_lib_ = lib;
    set_jpege_chan_id_ = set_jpege_chan_id;
    valloc_fd_ = valloc_fd;
    return true;
}

struct MppEncoderBackend::Source {
    int fd;
    const void* ptr;
    size_t capacity;
    int width, height, stride, virtual_height;
    PIXEL_FORMAT_E format;
    MB_BLK mb;
};

bool MppEncoderBackend::encodeImage(const ImageBuffer& img, MppEncodedPacket& out,
                                    const MppJpegSink* sink) {
    if (!img.is_valid()) return false;
    return encodeSource({img.is_zero_copy() ? img.get_dma_fd() : -1, img.get_data(), img.get_size(),
                         img.width, img.height, img.w_stride, img.h_stride, img.format, MB_INVALID_HANDLE},
                        out, sink);
}

bool MppEncoderBackend::encodeFrameInfo(const VIDEO_FRAME_INFO_S& frame, MppEncodedPacket& out) {
    const auto& v = frame.stVFrame;
    if (v.pMbBlk == MB_INVALID_HANDLE) return false;
    const auto size = RK_MPI_MB_GetSize(v.pMbBlk);
    if (size > SIZE_MAX) return false;
    return encodeSource({RK_MPI_MB_Handle2Fd(v.pMbBlk), RK_MPI_MB_Handle2VirAddr(v.pMbBlk),
                         static_cast<size_t>(size), int(v.u32Width), int(v.u32Height),
                         int(v.u32VirWidth ? v.u32VirWidth : v.u32Width),
                         int(v.u32VirHeight ? v.u32VirHeight : v.u32Height), v.enPixelFormat, v.pMbBlk},
                        out, nullptr);
}

bool MppEncoderBackend::encodeSource(const Source& src, MppEncodedPacket& out, const MppJpegSink* sink) {
    using namespace visiong::bufstate;
    const bool gray = src.format == visiong::kGray8Format && config_.format == RK_FMT_YUV420SP;
    if (!configured_ || src.width != config_.width || src.height != config_.height ||
        (!gray && src.format != config_.format) ||
        (sink && config_.codec != static_cast<int>(MppCodec::JPEG))) return false;
    const int bits = gray ? 8 : get_bpp_for_format(src.format);
    const PixelLayout from(src.width, src.height, bits, src.stride, src.virtual_height, src.capacity);
    const auto view = make_dma_view(src.fd, const_cast<void*>(src.ptr), src.capacity);
    bool submitted = false;
    if (import_enabled_ && !gray && src.fd >= 0 && int(from.pitch) == hor_stride_ &&
        src.virtual_height == ver_stride_) {
        if (src.mb != MB_INVALID_HANDLE) prepare_mb_device_read(src.mb, src.fd, BufferOwner::MPP);
        else prepare_device_read(view, BufferOwner::MPP);

        // The RV1106 MPP implementation takes ownership of the supplied fd.
        // Never lend it the camera queue's original descriptor or CPU mapping.
        const int owned = fcntl(src.fd, F_DUPFD_CLOEXEC, 3);
        if (owned >= 0) {
            MppBufferInfo descriptor{};
            descriptor.type = MPP_BUFFER_TYPE_EXT_DMA;
            descriptor.fd = owned;
            descriptor.size = src.capacity;
            descriptor.index = -1;
            MppBuffer borrowed = nullptr;
            const MPP_RET result = mpp_buffer_import(&borrowed, &descriptor);
            if (!borrowed || mpp_buffer_get_fd(borrowed) != owned) ::close(owned);
            struct Release {
                MppBuffer buffer;
                ~Release() { if (buffer) mpp_buffer_put(buffer); }
            } release{borrowed};
            if (result == MPP_OK && borrowed) {
                const bool ok = encodeCurrentFrame(borrowed, true, submitted, out, sink);
                if (submitted) return ok; // Never retry after the device accepted the frame.
            }
            import_enabled_ = false;
        }
    }

    // Delay the staging allocation until a CPU, padded or grayscale frame needs it.
    if (!src.ptr) return false;
    const size_t size = mpp_buffer_size_for_format(hor_stride_, ver_stride_, config_.format);
    if (!input_buf_) {
        MppBuffer input = nullptr;
        if (mpp_buffer_get(nullptr, &input, size) != MPP_OK || !input) return false;
        input_buf_ = input;
    }
    auto* dst = static_cast<unsigned char*>(mpp_buffer_get_ptr(static_cast<MppBuffer>(input_buf_)));
    if (!dst) return false;
    if (src.mb != MB_INVALID_HANDLE) prepare_mb_cpu_read(src.mb, src.fd);
    else prepare_cpu_read(view);
    const int pixels = bits == 12 ? hor_stride_ : hor_stride_ / (bits / 8);
    const PixelLayout to(src.width, src.height, bits, pixels, ver_stride_, size);
    // The valloc mapping can be refreshed on each submission. On RV1106 a
    // one-time neutral UV fill corrupted the second and subsequent gray JPEGs.
    if (gray) {
        const size_t uv = size_t(hor_stride_) * ver_stride_;
        std::memset(dst + uv, 128, uv / 2);
    }
    copy_pixels(dst, to, src.ptr, from);
    return encodeCurrentFrame(input_buf_, false, submitted, out, sink);
}

bool MppEncoderBackend::encodeCurrentFrame(void* input_buf_ptr, bool imported, bool& submitted,
                                           MppEncodedPacket& out_packet, const MppJpegSink* sink) {
    if (!configured_ || !ctx_ || !mpi_ || !input_buf_ptr) return false;
    MppBuffer input_buf = static_cast<MppBuffer>(input_buf_ptr);
    MppFrame frame = nullptr;
    MPP_RET ret = mpp_frame_init(&frame);
    if (ret != MPP_OK || !frame) return false;
    mpp_frame_set_width(frame, static_cast<RK_U32>(config_.width));
    mpp_frame_set_height(frame, static_cast<RK_U32>(config_.height));
    mpp_frame_set_hor_stride(frame, static_cast<RK_U32>(hor_stride_));
    mpp_frame_set_ver_stride(frame, static_cast<RK_U32>(ver_stride_));
    mpp_frame_set_fmt(frame, to_mpp_format(config_.format));
    mpp_frame_set_pts(frame, 0);
    mpp_frame_set_eos(frame, static_cast<MppCodec>(config_.codec) == MppCodec::JPEG ? 1 : 0);
    mpp_frame_set_buffer(frame, input_buf);
    if (static_cast<MppCodec>(config_.codec) == MppCodec::JPEG && set_jpege_chan_id_) {
        reinterpret_cast<PFN_mpp_frame_set_jpege_chan_id>(set_jpege_chan_id_)(frame, -1);
    }

    auto* mpi = static_cast<MppApiExt*>(mpi_);
    auto ctx = static_cast<MppCtx>(ctx_);
    ret = mpi->encode_put_frame(ctx, frame);
    mpp_frame_deinit(&frame);
    if (ret != MPP_OK) {
        logFailureOnce("encode_put_frame", ret);
        return false;
    }
    submitted = true;
    MppPacketExt encoded{};
    MppPacket output = nullptr;
    constexpr int kPacketRetries = 40;
    for (int tries = 0; tries < kPacketRetries; ++tries) {
        encoded = {};
        output = reinterpret_cast<MppPacket>(&encoded);
        ret = mpi->encode_get_packet(ctx, &output);
        if (ret != MPP_OK || (output && encoded.len)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (ret != MPP_OK || !output || !encoded.len) {
        logFailureOnce("encode_get_packet", ret);
        // Drain the device before giving the slot back to the camera. Never
        // deliver a previous submission as the next image after a timeout.
        mpi->reset(ctx);
        configured_ = false;
        return false;
    }

    struct ReleaseOutput {
        MppApiExt* mpi;
        MppCtx ctx;
        MppPacket* output;
        int fd = -1;
        void* addr = MAP_FAILED;
        size_t length = 0;
        ~ReleaseOutput() {
            if (addr != MAP_FAILED) munmap(addr, length);
            if (fd >= 0) ::close(fd);
            if (mpi->encode_release_packet) mpi->encode_release_packet(ctx, output);
        }
    } owner{mpi, ctx, &output};
    if (encoded.len > encoded.buf_size) return false;
    VallocMb mb{};
    mb.struct_size = sizeof(mb);
    mb.mpi_buf_id = static_cast<int>(encoded.u64priv_data);
    mb.dma_buf_fd = -1;
    if (::ioctl(valloc_fd_, kVallocIoctlMbGetFd, &mb) != 0 || mb.dma_buf_fd < 0) {
        logFailureOnce("valloc_mb_get_fd", MPP_NOK);
        return false;
    }
    owner.fd = mb.dma_buf_fd;
    owner.length = encoded.buf_size;
    owner.addr = mmap(nullptr, owner.length, PROT_READ, MAP_SHARED, owner.fd, 0);
    if (owner.addr == MAP_FAILED) {
        logFailureOnce("mmap_packet", MPP_NOK);
        return false;
    }
    const auto* data = static_cast<const unsigned char*>(owner.addr);
    const size_t start = encoded.offset % owner.length;
    const size_t first = std::min<size_t>(encoded.len, owner.length - start);
    if (sink) return (*sink)({data + start, first, data, encoded.len - first, imported});

    out_packet.data.reserve(encoded.len);
    out_packet.data.insert(out_packet.data.end(), data + start, data + start + first);
    if (encoded.len > first) out_packet.data.insert(out_packet.data.end(), data, data + (encoded.len - first));
    out_packet.pack_count = out_packet.pack_capacity = out_packet.packs_appended = 1;
    bool keyframe = false;
    extract_codec_data_from_annexb(out_packet.data, static_cast<MppCodec>(config_.codec),
                                   out_packet.codec_data, keyframe);
    out_packet.is_keyframe = keyframe;
    return true;
}

bool MppEncoderBackend::requestIDR() {
    if (!configured_ || !ctx_ || !mpi_) {
        return false;
    }
    return static_cast<MppApi*>(mpi_)->control(static_cast<MppCtx>(ctx_), MPP_ENC_SET_IDR_FRAME, nullptr) == MPP_OK;
}

void MppEncoderBackend::logFailureOnce(const char* stage, int ret) {
    if (logged_failure_) {
        return;
    }
    logged_failure_ = true;
    VISIONG_LOG_WARN("MppEncoderManager", "MPP encoder failed at " << stage << " ret=" << ret << ".");
}

}  // namespace visiong::mpp
