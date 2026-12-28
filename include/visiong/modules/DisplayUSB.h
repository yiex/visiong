// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef VISIONG_MODULES_DISPLAYUSB_H
#define VISIONG_MODULES_DISPLAYUSB_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

class ImageBuffer;

struct DisplayUSBStats {
    uint64_t sent = 0;
    uint64_t bytes = 0;
    uint64_t dma_inputs = 0;
    uint64_t staged_inputs = 0;
    uint64_t wrapped_packets = 0;
    uint64_t errors = 0;
    uint64_t submitted = 0;
    uint64_t superseded = 0;
    uint64_t queue_copies = 0;
    bool pending = false;
    bool busy = false;
};

// The board service supplies a connected socket in VGP_FD and commands on stdin.
class DisplayUSB {
  public:
    explicit DisplayUSB(int jpeg_quality = 75, int mpp_channel = -1);
    ~DisplayUSB();
    DisplayUSB(const DisplayUSB&) = delete;
    DisplayUSB& operator=(const DisplayUSB&) = delete;

    static bool available() noexcept;
    bool init(int jpeg_quality = 75, int mpp_channel = -1);
    bool display(const ImageBuffer& img_buf);
    bool show(const ImageBuffer& image) { return display(image); }
    // One active and at most one waiting frame. DMA images are retained, so
    // treat them as read-only until flush(), or request an isolated copy.
    // Non-DMA sources are always copied before submit returns.
    bool submit(const ImageBuffer& image, bool copy = false);
    bool flush(int timeout_ms = 2000);
    bool send_jpeg(const void* jpeg, std::size_t size,
                   std::uint32_t width = 0, std::uint32_t height = 0);
    DisplayUSBStats stats() const;
    int quality() const;
    void set_quality(int value);
    int get_mpp_channel() const;
    bool is_initialized() const;
    void release();
    void close() { release(); }

    // Returns one complete line without CR/LF. Incomplete lines stay buffered.
    static bool read_command(std::string& line);

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

#endif  // VISIONG_MODULES_DISPLAYUSB_H
