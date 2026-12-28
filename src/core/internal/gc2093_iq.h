// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "gc2093_mode.h"
#include <array>
#include <cstdlib>
#include <cstdint>
#include <vector>

namespace visiong::camera {

// The shipped GC2093 tuning has two scenes (14 daylight, 15 night profiles).
// Pin both complete J2S files. A new calibration or layout must be reverified
// against j2s4b before these offsets may be used again.
constexpr auto gc_iq_file = "gc2093_SIDA209300461_60IRC_F20.bin";
constexpr auto gc_full_sha = "11c52e848ac0ee4ef41f883a1210cd1bbd9b80104106ae81d0a18121e6b3c681";
constexpr size_t gc_iq_bytes = 267796;

inline std::vector<uint8_t> checked_gc_iq(const std::string& dir, const char* expected) {
    std::ifstream file(dir + gc_iq_file, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != std::streamoff(gc_iq_bytes))
        throw std::runtime_error("GC2093: missing IQ or unsupported layout");
    std::vector<uint8_t> data(gc_iq_bytes);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(data.data()), data.size()) ||
        runtime_digest::sha256_hex(data) != expected)
        throw std::runtime_error("GC2093: unrecognized IQ calibration");
    return data;
}

inline bool valid_gc_origin(const SensorWindow& w, int x, int y) {
    return w.digest && x >= 0 && y >= 0 && !((x | y) & 1) &&
        unsigned(x) <= 1920u - w.width && unsigned(y) <= 1080u - w.height;
}

struct MeshPair { unsigned index, left, right; };
inline std::array<MeshPair,17> gc_mesh_axis(unsigned origin, unsigned length, bool vertical) {
    // The factory grid uses 120 pixel columns and alternating 67/68 pixel
    // rows. Destination boundaries are rounded exactly as in window_iq.py.
    auto edge = [vertical](unsigned k) { return vertical ? 135 * k / 2 : 120 * k; };
    std::array<MeshPair,17> axis{};
    unsigned k=0;
    for (unsigned i=0; i<17; ++i) {
        unsigned p = origin + (length * i + 8) / 16;
        while (k < 15 && p >= edge(k+1)) ++k;
        axis[i] = {k, edge(k+1) - p, p - edge(k)};
    }
    return axis;
}

inline std::vector<uint8_t> gc_offset_iq(const std::string& base, const std::string& dir,
                                         const SensorWindow& mode, int x, int y) {
    if (!valid_gc_origin(mode,x,y))
        throw std::invalid_argument("GC2093: invalid window position");
    const auto full = checked_gc_iq(base, gc_full_sha);
    auto out = checked_gc_iq(dir, mode.digest);
    const auto xs = gc_mesh_axis(x, mode.width, false);
    const auto ys = gc_mesh_axis(y, mode.height, true);
    constexpr size_t night = 208324, stride = 2412, plane = 17 * 17 * 2;
    static_assert(night + 14*stride + 4*plane <= gc_iq_bytes);
    for (unsigned tab=0; tab<29; ++tab) {
        const size_t offset = tab < 14 ? 116036 + tab*stride : night + (tab-14)*stride;
        for (unsigned c=0; c<4; ++c) {
            const size_t channel = offset + c*plane;
            auto gain = [&](unsigned i) -> unsigned {
                const auto* p = full.data() + channel + 2*i;
                return p[0] + 256u*p[1];
            };
            size_t dest = channel;
            for (auto v: ys) for (auto u: xs) {
                const unsigned i = 17*v.index + u.index;
                const unsigned area = (u.left+u.right)*(v.left+v.right);
                const unsigned sum = v.left*(u.left*gain(i) + u.right*gain(i+1)) +
                                     v.right*(u.left*gain(i+17) + u.right*gain(i+18));
                const unsigned sample = (sum + area/2) / area;
                out[dest++] = uint8_t(sample);
                out[dest++] = uint8_t(sample >> 8);
            }
        }
    }
    return out;
}

// AIQ loads the calibration synchronously at init/prepare. A unique directory
// in tmpfs isolates sessions and avoids writing or replacing /etc/iqfiles.
class LocalWindowIq {
public:
    LocalWindowIq() = default;
    LocalWindowIq(const LocalWindowIq&) = delete;
    LocalWindowIq& operator=(const LocalWindowIq&) = delete;
    std::string create(const std::vector<uint8_t>& bytes) {
        if (!::mkdtemp(path_)) throw std::runtime_error("GC2093: cannot create IQ directory");
        created_ = true;
        std::string dir = std::string(path_) + '/';
        name_ = dir + gc_iq_file;
        std::ofstream file(name_, std::ios::binary);
        file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        file.close();
        if (!file) throw std::runtime_error("GC2093: cannot write session IQ");
        return dir;
    }
    ~LocalWindowIq() {
        if (!name_.empty()) ::unlink(name_.c_str());
        if (created_) ::rmdir(path_);
    }
private:
    char path_[32] = "/tmp/visiong-iq-XXXXXX";
    bool created_ = false;
    std::string name_;
};
} // namespace visiong::camera
