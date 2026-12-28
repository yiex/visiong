// SPDX-License-Identifier: LGPL-3.0-or-later
#include "stb_image.h"
#include <cstring>
#include <iomanip>
#include <ctime>
#include "visiong/core/ImageBuffer.h"
#include "visiong/core/BufferStateMachine.h"
#include "visiong/core/RgaHelper.h"
#include "core/internal/logger.h"
#include "core/internal/rga_utils.h"
#include "core/internal/pixel_layout.h"
#include "im2d.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/core.hpp>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <vector>
#include <cmath>
#include <numeric>
#include <map>
#include "quirc.h"
#include <chrono>
#include <random>
#include "visiong/modules/MppEncoderManager.h"
#include "visiong/modules/MppRecorder.h"
#include <fstream>
#include "stb_image_write.h"
#include "visiong/common/build_config.h"
#if VISIONG_WITH_IVE
#include "visiong/modules/IVE.h"
#endif
#include "visiong/common/pixel_format.h"
#include "common/internal/string_utils.h"
#include "modules/internal/mpp_utils.h"
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#ifndef CV_PI
#define CV_PI 3.1415926535897932384626433832795
#endif

// ============================================================================
ImageBuffer ImageBuffer::load(const std::string& filepath) {
    int w, h, channels;
    unsigned char* data = stbi_load(filepath.c_str(), &w, &h, &channels, 0);

    if (!data) {
        throw std::runtime_error("Failed to load image: " + std::string(stbi_failure_reason()));
    }

    PIXEL_FORMAT_E format;
    switch (channels) {
        case 1: format = visiong::kGray8Format; break;
        case 3: format = RK_FMT_RGB888; break;
        case 4: format = RK_FMT_RGBA8888; break;
        default:
            stbi_image_free(data);
            throw std::runtime_error("Unsupported number of channels: " + std::to_string(channels));
    }

    size_t data_size = static_cast<size_t>(w) * h * channels;
    std::vector<unsigned char> img_data(data, data + data_size);
    stbi_image_free(data);

    ImageBuffer temp_raw_img(w, h, format, std::move(img_data));

    // Align to hardware-friendly dimensions for downstream RGA paths.
    // 将尺寸对齐到更适合下游 RGA 路径的硬件边界。
    const int aligned_w = (w + 15) & ~15;
    const int aligned_h = (h + 1) & ~1;

    if (w == aligned_w && h == aligned_h) {
        return temp_raw_img;
    }

    try {
        return temp_raw_img.resize(aligned_w, aligned_h);
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to align loaded image with RGA: " + std::string(e.what()));
    }
}

void ImageBuffer::save_hsv_bin(const std::string& filepath) const {
    if (!is_valid()) throw std::runtime_error("save_hsv_bin: Invalid ImageBuffer");
    if (filepath.empty()) throw std::runtime_error("save_hsv_bin: filepath must not be empty.");

    ImageBuffer hsv_buf;
    bool used_ive_path = false;

#if VISIONG_WITH_IVE
    if (format == RK_FMT_YUV420SP || format == RK_FMT_YUV420SP_VU) {
        auto& ive = IVE::get_instance();
        hsv_buf = ive.yuv_to_hsv(*this, true);
        used_ive_path = true;
    }
#endif

    if (!hsv_buf.is_valid()) {
        // Fall back to OpenCV conversion when IVE is disabled or the source is not YUV.
        // 当 IVE 被关闭或输入并非 YUV 时，回退到 OpenCV 颜色空间转换。
        const ImageBuffer& bgr = this->get_bgr_version();
        visiong::bufstate::prepare_cpu_read(bgr);

        cv::Mat bgr_mat(
            bgr.height,
            bgr.width,
            CV_8UC3,
            const_cast<void*>(bgr.get_data()),
            static_cast<size_t>(bgr.w_stride) * 3);
        cv::Mat hsv_mat;
        cv::cvtColor(bgr_mat, hsv_mat, cv::COLOR_BGR2HSV_FULL);

        const size_t hsv_size = hsv_mat.total() * hsv_mat.elemSize();
        std::vector<unsigned char> hsv_data(hsv_mat.data, hsv_mat.data + hsv_size);
        hsv_buf = ImageBuffer(hsv_mat.cols, hsv_mat.rows, RK_FMT_RGB888, std::move(hsv_data));
    }

    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs) throw std::runtime_error("save_hsv_bin: Failed to create " + filepath);
    visiong::bufstate::prepare_cpu_read(hsv_buf);
    const auto* hsv = static_cast<const char*>(hsv_buf.get_data());
    for (int row = 0; row < hsv_buf.height; ++row) {
        ofs.write(hsv + size_t(row) * hsv_buf.w_stride * 3, size_t(hsv_buf.width) * 3);
    }
    if (!ofs) throw std::runtime_error("save_hsv_bin: failed to write " + filepath);
    ofs.close();

    VISIONG_LOG_DEBUG("ImageBuffer", "HSV raw data saved to: " << filepath
                       << (used_ive_path ? " (IVE path)" : " (OpenCV fallback)"));
}

void ImageBuffer::save_mpp_jpg(const std::string& filepath, int quality) const {
    if (!is_valid()) throw std::runtime_error("save_mpp_jpg: Invalid ImageBuffer");
    if (filepath.empty()) throw std::runtime_error("save_mpp_jpg: filepath must not be empty.");
    const int normalized_quality = visiong::mpp::clamp_quality(quality);

    auto& mpp = MppEncoderManager::getInstance();
    MppEncoderManager::ScopedUser user(mpp);

    if (mpp.isInitialized() && !mpp.canReconfigure()) {
        if (mpp.getWidth() != this->width ||
            mpp.getHeight() != this->height ||
            mpp.getFormat() != this->format ||
            mpp.getCodec() != MppCodec::JPEG ||
            mpp.getQuality() != normalized_quality) {
            std::stringstream err;
            err << "MPP Conflict: Hardware is busy with "
                << mpp.getWidth() << "x" << mpp.getHeight() << " [" << PixelFormatToString(mpp.getFormat()) << "]. "
                << "Cannot save image with " << this->width << "x" << this->height << " [" << PixelFormatToString(this->format) << "].";
            throw std::runtime_error(err.str());
        }
    }
    std::vector<unsigned char> jpg_data = mpp.encodeToJpeg(*this, normalized_quality);

    if (jpg_data.empty()) {
        throw std::runtime_error("save_mpp_jpg: MPP hardware encoding failed (returned empty data).");
    }

    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs) throw std::runtime_error("save_mpp_jpg: Failed to open file for writing: " + filepath);
    ofs.write(reinterpret_cast<const char*>(jpg_data.data()), jpg_data.size());
    if (!ofs) throw std::runtime_error("save_mpp_jpg: Failed to write file: " + filepath);
    ofs.close();
}

namespace {
std::string get_ext_lower(const std::string& filepath) {
    size_t dot = filepath.rfind('.');
    if (dot == std::string::npos) return {};
    return visiong::to_lower_copy(filepath.substr(dot + 1));
}

enum class SaveContainer {
    ANNEXB = 0,
    MP4 = 1
};

SaveContainer resolve_container(const std::string& container, const std::string& filepath) {
    const std::string c = visiong::to_lower_copy(container);
    if (c.empty() || c == "auto") {
        return (get_ext_lower(filepath) == "mp4") ? SaveContainer::MP4 : SaveContainer::ANNEXB;
    }
    if (c == "mp4") return SaveContainer::MP4;
    if (c == "annexb" || c == "raw" || c == "h264" || c == "h265") return SaveContainer::ANNEXB;
    throw std::invalid_argument("save_mpp_h26x: container must be 'auto', 'annexb', or 'mp4'.");
}

MppCodec resolve_video_codec(const std::string& codec, const std::string& filepath) {
    const std::string c = visiong::to_lower_copy(codec);
    if (c.empty() || c == "auto") {
        const std::string ext = get_ext_lower(filepath);
        return (ext == "h265" || ext == "hevc") ? MppCodec::H265 : MppCodec::H264;
    }
    if (c == "h264" || c == "avc") return MppCodec::H264;
    if (c == "h265" || c == "hevc") return MppCodec::H265;
    throw std::invalid_argument("save_video: codec must be 'auto', 'h264', or 'h265'.");
}

MppRecorder::Codec to_recorder_codec(MppCodec codec) {
    return (codec == MppCodec::H265) ? MppRecorder::Codec::H265 : MppRecorder::Codec::H264;
}

bool is_file_empty(const std::string& filepath) {
    std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
    if (!ifs) return true;
    std::streampos size = ifs.tellg();
    return size <= 0;
}

void replace_all(std::string& text, const std::string& from, const std::string& to) {
    size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
}

std::string user_friendly_encoder_error(std::string detail) {
    const std::vector<std::pair<std::string, std::string>> replacements = {
        {"save_mpp_h26x", "save_video"},
        {"save_mpp_jpg", "save_jpg"},
        {"MppRecorder", "video recorder"},
        {"MPP", "video encoder"},
        {"mpp", "video encoder"},
    };
    for (const auto& pair : replacements) {
        replace_all(detail, pair.first, pair.second);
    }
    return detail;
}

bool starts_with(const std::string& text, const std::string& prefix) {
    return text.size() >= prefix.size() && text.compare(0, prefix.size(), prefix) == 0;
}

bool is_file_io_error(const std::string& detail) {
    return detail.find("Failed to open file") != std::string::npos ||
           detail.find("Failed to write file") != std::string::npos ||
           detail.find("filepath must not be empty") != std::string::npos;
}

bool should_fallback_to_software_jpeg(const std::exception& e) {
    const std::string detail = e.what();
    return !is_file_io_error(detail);
}

std::string user_jpeg_error(const std::exception& e) {
    std::string detail = user_friendly_encoder_error(e.what());
    if (starts_with(detail, "save_jpg:")) {
        return detail;
    }
    return "save_jpg: failed to save JPEG. " + detail;
}

std::string user_video_error(const std::exception& e) {
    std::string detail = user_friendly_encoder_error(e.what());
    if (starts_with(detail, "save_video:")) {
        return detail;
    }
    return "save_video: failed to save video frame. " + detail;
}

void save_jpeg_software(const ImageBuffer& img, const std::string& filepath, int quality) {
    const ImageBuffer& bgr_img = img.get_bgr_version();
    if (!bgr_img.is_valid()) {
        throw std::runtime_error("save_jpg: Failed to get a BGR version of the image for saving.");
    }

    std::vector<unsigned char> rgb_data;
    convert_bgr_to_compact_rgb(bgr_img, rgb_data);

    if (stbi_write_jpg(filepath.c_str(), bgr_img.width, bgr_img.height, 3, rgb_data.data(), quality) == 0) {
        throw std::runtime_error("save_jpg: Failed to write JPEG file.");
    }
}

void save_bmp_software(const ImageBuffer& img, const std::string& filepath) {
    const ImageBuffer& bgr_img = img.get_bgr_version();
    if (!bgr_img.is_valid()) {
        throw std::runtime_error("save: Failed to get a BGR version of the image for saving.");
    }

    std::vector<unsigned char> rgb_data;
    convert_bgr_to_compact_rgb(bgr_img, rgb_data);

    if (stbi_write_bmp(filepath.c_str(), bgr_img.width, bgr_img.height, 3, rgb_data.data()) == 0) {
        throw std::runtime_error("save: Failed to write BMP file.");
    }
}

void save_mpp_video_impl(const ImageBuffer& img, const std::string& filepath, MppCodec codec,
                          int quality, const std::string& rc_mode, int fps, bool append,
                          const std::string& container, bool mp4_faststart) {
    if (!img.is_valid()) throw std::runtime_error("save_mpp_h26x: Invalid ImageBuffer");
    if (filepath.empty()) throw std::runtime_error("save_mpp_h26x: filepath must not be empty.");
    const int normalized_quality = visiong::mpp::clamp_quality(quality);
    const int normalized_fps = visiong::mpp::clamp_record_fps(fps);
    const std::string normalized_rc_mode = visiong::mpp::normalize_rc_mode(rc_mode);
    const MppRcMode rc = (normalized_rc_mode == "vbr") ? MppRcMode::VBR : MppRcMode::CBR;

    const SaveContainer out_container = resolve_container(container, filepath);
    if (out_container == SaveContainer::MP4) {
        save_mpp_mp4_frame(filepath, to_recorder_codec(codec), img, normalized_quality,
                            normalized_rc_mode, normalized_fps, mp4_faststart, append);
        return;
    }

    auto& mpp = MppEncoderManager::getInstance();
    MppEncoderManager::ScopedUser user(mpp);

    if (mpp.isInitialized() && !mpp.canReconfigure()) {
        const bool shape_or_codec_conflict =
            (mpp.getWidth() != img.width || mpp.getHeight() != img.height || mpp.getFormat() != img.format ||
             mpp.getCodec() != codec);
        const bool encoder_param_conflict =
            (mpp.getQuality() != normalized_quality || mpp.getFps() != normalized_fps || mpp.getRcMode() != rc);
        if (shape_or_codec_conflict || encoder_param_conflict) {
            std::stringstream err;
            err << "MPP Conflict: Hardware is busy with "
                << mpp.getWidth() << "x" << mpp.getHeight() << " ["
                << PixelFormatToString(mpp.getFormat()) << "] "
                << (mpp.getCodec() == MppCodec::H264 ? "H264" : (mpp.getCodec() == MppCodec::H265 ? "H265" : "JPEG"))
                << " q=" << mpp.getQuality()
                << " fps=" << mpp.getFps()
                << " rc=" << (mpp.getRcMode() == MppRcMode::VBR ? "VBR" : "CBR")
                << ". Cannot save video with "
                << img.width << "x" << img.height << " ["
                << PixelFormatToString(img.format) << "] "
                << (codec == MppCodec::H264 ? "H264" : "H265")
                << " q=" << normalized_quality
                << " fps=" << normalized_fps
                << " rc=" << (rc == MppRcMode::VBR ? "VBR" : "CBR")
                << ".";
            throw std::runtime_error(err.str());
        }
    }

    MppEncodedPacket packet;
    if (!mpp.encodeToVideo(img, codec, normalized_quality, packet, normalized_fps, rc)) {
        throw std::runtime_error("save_mpp_h26x: MPP hardware encoding failed.");
    }
    if (packet.data.empty()) {
        throw std::runtime_error("save_mpp_h26x: MPP returned empty data.");
    }

    const bool need_prefix = (!append) || is_file_empty(filepath);
    std::ios::openmode mode = std::ios::binary | (append ? std::ios::app : std::ios::trunc);
    std::ofstream ofs(filepath, mode);
    if (!ofs) throw std::runtime_error("save_mpp_h26x: Failed to open file for writing: " + filepath);

    if (need_prefix && !packet.codec_data.empty()) {
        ofs.write(reinterpret_cast<const char*>(packet.codec_data.data()), packet.codec_data.size());
    }
    ofs.write(reinterpret_cast<const char*>(packet.data.data()), packet.data.size());
    if (!ofs) throw std::runtime_error("save_mpp_h26x: Failed to write file: " + filepath);
    ofs.close();
}
} // namespace

void ImageBuffer::save_mpp_h264(const std::string& filepath, int quality, const std::string& rc_mode,
                                 int fps, bool append, const std::string& container, bool mp4_faststart) const {
    save_mpp_video_impl(*this, filepath, MppCodec::H264, quality, rc_mode, fps, append, container, mp4_faststart);
}

void ImageBuffer::save_mpp_h265(const std::string& filepath, int quality, const std::string& rc_mode,
                                 int fps, bool append, const std::string& container, bool mp4_faststart) const {
    save_mpp_video_impl(*this, filepath, MppCodec::H265, quality, rc_mode, fps, append, container, mp4_faststart);
}

void ImageBuffer::save_jpg(const std::string& filepath, int quality) const {
    if (!is_valid()) {
        throw std::runtime_error("save_jpg: Cannot save an invalid ImageBuffer.");
    }
    if (filepath.empty()) {
        throw std::runtime_error("save_jpg: filepath must not be empty.");
    }
    const int normalized_quality = visiong::mpp::clamp_quality(quality);
    try {
        save_mpp_jpg(filepath, normalized_quality);
    } catch (const std::exception& e) {
        if (!should_fallback_to_software_jpeg(e)) {
            throw std::runtime_error(user_jpeg_error(e));
        }
        save_jpeg_software(*this, filepath, normalized_quality);
    }
}

void ImageBuffer::save_jpeg(const std::string& filepath, int quality) const {
    save_jpg(filepath, quality);
}

void ImageBuffer::save_video(const std::string& filepath, int quality, int fps, bool append,
                             const std::string& codec) const {
    try {
        const MppCodec resolved_codec = resolve_video_codec(codec, filepath);
        save_mpp_video_impl(*this, filepath, resolved_codec, quality, "cbr", fps, append, "auto", true);
    } catch (const std::exception& e) {
        throw std::runtime_error(user_video_error(e));
    }
}

void ImageBuffer::save(const std::string& filepath, int quality) const {
    if (!is_valid()) {
        throw std::runtime_error("save: Cannot save an invalid ImageBuffer.");
    }
    if (filepath.empty()) {
        throw std::runtime_error("save: filepath must not be empty.");
    }
    const int normalized_quality = visiong::mpp::clamp_quality(quality);

    std::string ext;
    size_t dot_pos = filepath.rfind('.');
    if (dot_pos != std::string::npos) {
        ext = filepath.substr(dot_pos + 1);
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char c){ return std::tolower(c); });
    }

    if (ext == "jpg" || ext == "jpeg") {
        save_jpg(filepath, normalized_quality);
        return;
    }

    if (ext == "bmp") {
        save_bmp_software(*this, filepath);

    } else if (ext == "png") {
        ImageBuffer rgba_img_owner;
        const ImageBuffer* rgba_img = this;

        if (this->format != RK_FMT_RGBA8888) {
            try {
                rgba_img_owner = this->to_format(RK_FMT_RGBA8888);
                rgba_img = &rgba_img_owner;
            } catch (const std::exception& e) {
                throw std::runtime_error("save: Failed to convert image to RGBA8888 for PNG: " + std::string(e.what()));
            }
        }
        
        if (!rgba_img->is_valid()) {
            throw std::runtime_error("save: Failed to get a valid RGBA image for saving as PNG.");
        }

        int stride_in_bytes = rgba_img->w_stride * 4;
        visiong::bufstate::prepare_cpu_read(*rgba_img);
        if (stbi_write_png(filepath.c_str(), rgba_img->width, rgba_img->height, 4, rgba_img->get_data(), stride_in_bytes) == 0) {
            throw std::runtime_error("save: Failed to write PNG file.");
        }

    } else {
        throw std::invalid_argument("save: Unsupported file extension '" + ext + "'. Supported formats are: jpg, jpeg, png, bmp.");
    }
}

// Copy DMA-backed image data into compact CPU-owned storage.
// 将 DMA 后端图像复制到紧凑的 CPU 自有存储中。
ImageBuffer& ImageBuffer::copy_from_dma(const RgaDmaBuffer& dma_buf) {
    const int w = dma_buf.get_width(), h = dma_buf.get_height();
    const auto fmt = static_cast<PIXEL_FORMAT_E>(dma_buf.get_mpi_format());
    const int bpp = get_bpp_for_format(fmt);
    const visiong::PixelLayout in(w, h, bpp, dma_buf.get_wstride(), dma_buf.get_hstride(), dma_buf.get_size());
    const visiong::PixelLayout out(w, h, bpp, w, h);
    std::vector<unsigned char> pixels(out.compact_bytes);
    visiong::bufstate::prepare_cpu_read(dma_buf);
    visiong::copy_pixels(pixels.data(), out, dma_buf.get_vir_addr(), in);
    *this = ImageBuffer(w, h, fmt, std::move(pixels));
    return *this;
}


ImageBuffer ImageBuffer::from_cv_mat(const cv::Mat& mat, PIXEL_FORMAT_E format) {
    if (mat.empty()) {
        throw std::runtime_error("from_cv_mat: Input cv::Mat is empty.");
    }
    if (!((mat.type() == CV_8UC3 && (format == RK_FMT_BGR888 || format == RK_FMT_RGB888)) ||
          (mat.type() == CV_8UC4 && (format == RK_FMT_BGRA8888 || format == RK_FMT_RGBA8888)) ||
          (mat.type() == CV_8UC1 && format == visiong::kGray8Format))) {
        throw std::runtime_error("from_cv_mat: Mat type and format mismatch.");
    }
    return ImageBuffer(mat.cols, mat.rows, format, std::vector<unsigned char>(mat.data, mat.data + mat.total() * mat.elemSize()));
}

// Returns a non-owning BGR cv::Mat view over ImageBuffer storage.
// 返回一个不拥有数据所有权的 BGR cv::Mat 视图。
static cv::Mat image_buffer_to_bgr_mat_view(const ImageBuffer& img_buf) {
    if (!img_buf.is_valid()) return cv::Mat();
    const ImageBuffer& bgr_version = img_buf.get_bgr_version();
    visiong::bufstate::prepare_cpu_read(bgr_version);
    
    cv::Mat view(bgr_version.height, bgr_version.w_stride, CV_8UC3, const_cast<void*>(bgr_version.get_data()));
    
    if (bgr_version.w_stride != bgr_version.width) {
        return view(cv::Rect(0, 0, bgr_version.width, bgr_version.height));
    }
    return view;
}

// Cached grayscale view accessor.
// 灰度缓存视图访问器。
const ImageBuffer& ImageBuffer::get_bgr_version() const {
    if (this->format == RK_FMT_BGR888) {
        return *this;
    }
    if (!m_cached_bgr) {
        m_cached_bgr = std::make_unique<ImageBuffer>(this->to_format(RK_FMT_BGR888));
    }
    return *m_cached_bgr;
}

ImageBuffer& ImageBuffer::clear_chroma() {
    if (!is_valid() || !visiong::is_yuv420sp_format(format))
        throw std::invalid_argument("clear_chroma requires an NV12 or NV21 image");
    const visiong::PixelLayout layout(width, height, 12, w_stride, h_stride, get_size());
    visiong::bufstate::prepare_cpu_write(*this);
    auto* uv = static_cast<uint8_t*>(get_data()) + layout.chroma_offset;
    if (layout.pitch == layout.row_bytes) {
        std::memset(uv, 128, layout.row_bytes * layout.chroma_rows);
    } else {
        for (size_t y = 0; y < layout.chroma_rows; ++y)
            std::memset(uv + y * layout.pitch, 128, layout.row_bytes);
    }
    visiong::bufstate::mark_cpu_write(*this);
    return *this;
}

ImageBuffer ImageBuffer::luma() const {
    const bool yuv = visiong::is_yuv420sp_format(format);
    if (!is_valid() || (!yuv && format != visiong::kGray8Format))
        throw std::invalid_argument("luma requires a GRAY8, NV12 or NV21 image");
    const visiong::PixelLayout in(width, height, yuv ? 12 : 8, w_stride, h_stride, get_size());
    auto owner = retain_storage();
    // Keep the DMA allocation extent so Y and YUV share a single cache state.
    // PixelLayout, not the backing allocation, defines the public plane shape.
    ImageBuffer gray(width, height, visiong::kGray8Format, owner.get(),
                     is_dma() || !yuv ? get_size() : in.chroma_offset, owner);
    gray.w_stride = w_stride;
    gray.h_stride = h_stride;
    gray.m_dma_fd = m_dma_fd;
    if (m_mb_blk != MB_INVALID_HANDLE) {
        gray.m_mb_blk = m_mb_blk;
        gray.m_mb_blk_handle_sptr = std::move(gray.m_external_keep_alive);
    }
    return gray;
}

const ImageBuffer& ImageBuffer::get_gray_version() const {
    if (format == visiong::kGray8Format) return *this;
    if (!m_cached_gray)
        m_cached_gray = std::make_unique<ImageBuffer>(
            visiong::is_yuv420sp_format(format) ? luma() : to_grayscale());
    return *m_cached_gray;
}

ImageBuffer ImageBuffer::rotate(int angle_degrees) const {
    if (!is_valid()) throw std::runtime_error("rotate: invalid source image");

    if (angle_degrees != 90 && angle_degrees != 180 && angle_degrees != 270)
        throw std::invalid_argument("rotate: angle must be 90, 180, or 270.");
    return transform(angle_degrees == 180 ? width : height,
                     angle_degrees == 180 ? height : width, format, {}, angle_degrees);
}

ImageBuffer ImageBuffer::flip(bool horizontal, bool vertical) const {
    if (!is_valid()) throw std::runtime_error("flip: invalid source image");
    if (!horizontal && !vertical) return copy();
    if (horizontal && vertical) return rotate(180);
    return transform_impl(width, height, format, {},
                          horizontal ? IM_HAL_TRANSFORM_FLIP_H : IM_HAL_TRANSFORM_FLIP_V);
}

ImageBuffer ImageBuffer::copy() const {
    if (!is_valid()) {
        return ImageBuffer();
    }

    ImageBuffer cloned;
    cloned.width = width;
    cloned.height = height;
    cloned.w_stride = w_stride;
    cloned.h_stride = h_stride;
    cloned.format = format;
    cloned.m_full_range = m_full_range;

    cloned.m_is_zero_copy = false;
    cloned.m_mb_blk_handle_sptr = nullptr;
    cloned.m_dma_buf_sptr = nullptr;
    cloned.m_external_keep_alive = nullptr;
    cloned.m_mb_blk = MB_INVALID_HANDLE;
    cloned.m_dma_fd = -1;
    cloned.m_vir_addr = nullptr;
    cloned.m_size = m_size;

    if (m_size > 0) {
        cloned.m_user_data.resize(m_size);
        if (this->is_zero_copy() && this->get_dma_fd() >= 0) {
            visiong::bufstate::prepare_cpu_read(*this);
        }
        const void* src = get_data();
        if (src == nullptr) {
            throw std::runtime_error("copy: source buffer data pointer is null.");
        }
        std::memcpy(cloned.m_user_data.data(), src, m_size);
    }

    return cloned;
}

// ============================================================================
// ============================================================================
// Analysis and shape-detection methods are implemented in ImageBufferAnalysis.cpp.
// 分析与形状检测方法实现位于 ImageBufferAnalysis.cpp。

// warp_perspective implementation.
// warp_perspective 的实现。
ImageBuffer ImageBuffer::warp_perspective(const Polygon& quad, int out_width, int out_height) const {
    if (!is_valid()) {
        throw std::runtime_error("warp_perspective: cannot operate on an invalid ImageBuffer.");
    }
    if (quad.size() != 4) {
        throw std::invalid_argument("warp_perspective: input quadrilateral must have exactly 4 points.");
    }
    if (out_width <= 0 || out_height <= 0) {
        throw std::invalid_argument("warp_perspective: output width and height must be positive.");
    }

    cv::Mat src_mat = image_buffer_to_bgr_mat_view(*this);
    if (src_mat.empty()) {
        throw std::runtime_error("warp_perspective: failed to get a valid cv::Mat view from the ImageBuffer.");
    }

    std::vector<cv::Point2f> src_points;
    for (const auto& p_tuple : quad) {
        src_points.emplace_back(static_cast<float>(std::get<0>(p_tuple)), static_cast<float>(std::get<1>(p_tuple)));
    }

    std::vector<cv::Point2f> dst_points = {
        {0.0f, 0.0f},
        {static_cast<float>(out_width - 1), 0.0f},
        {static_cast<float>(out_width - 1), static_cast<float>(out_height - 1)},
        {0.0f, static_cast<float>(out_height - 1)}
    };

    cv::Mat transform_matrix = cv::getPerspectiveTransform(src_points, dst_points);

    cv::Mat dst_mat;
    cv::warpPerspective(src_mat, dst_mat, transform_matrix, cv::Size(out_width, out_height));

    return ImageBuffer::from_cv_mat(dst_mat, RK_FMT_BGR888);
}


// Drawing, binarization, and blending methods are implemented in ImageBufferDrawing.cpp.
// 绘制、二值化与混合方法实现位于 ImageBufferDrawing.cpp。

