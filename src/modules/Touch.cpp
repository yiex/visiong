// SPDX-License-Identifier: LGPL-3.0-or-later
#include "visiong/modules/Touch.h"
#include "common/internal/string_utils.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <iostream>
#include <linux/i2c-dev.h>
#include <netinet/in.h>
#include <sstream>
#include <stdexcept>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint8_t kFt6336uVendorRegister = 0xA8;
constexpr uint8_t kFt6336uTouchCountRegister = 0x02;
constexpr uint8_t kFt6336uVendorId = 0x11;

constexpr uint16_t kGt911ConfigVersion = 0x8047;
constexpr uint16_t kGt911StatusRegister = 0x814E;
constexpr uint16_t kGt911Point1Register = 0x814F;
constexpr uint8_t kGt911MaxTouchPoints = 5;
constexpr uint8_t kGt911PointSize = 8;
constexpr uint8_t kGt911DefaultAddress = 0x5D;
constexpr int kFakeTouchDefaultPort = 8765;
constexpr int kFakeTouchDefaultHoldMs = 0;
constexpr int kFakeTouchDefaultStaleMs = 2000;

bool read_registers_8bit(int fd, uint8_t reg_start, uint8_t* buffer, int len) {
    if (fd < 0) {
        return false;
    }
    if (write(fd, &reg_start, 1) != 1) {
        return false;
    }
    if (::read(fd, buffer, len) != len) {
        return false;
    }
    return true;
}

bool read_registers_16bit(int fd, uint16_t reg_start, uint8_t* buffer, int len) {
    if (fd < 0) {
        return false;
    }
    uint8_t addr[2] = {static_cast<uint8_t>(reg_start >> 8), static_cast<uint8_t>(reg_start & 0xFF)};
    if (write(fd, addr, sizeof(addr)) != static_cast<ssize_t>(sizeof(addr))) {
        return false;
    }
    if (::read(fd, buffer, len) != len) {
        return false;
    }
    return true;
}

bool write_register_16bit(int fd, uint16_t reg, uint8_t value) {
    if (fd < 0) {
        return false;
    }
    uint8_t buf[3] = {static_cast<uint8_t>(reg >> 8), static_cast<uint8_t>(reg & 0xFF), value};
    if (write(fd, buf, sizeof(buf)) != static_cast<ssize_t>(sizeof(buf))) {
        return false;
    }
    return true;
}

TouchPoint apply_rotation(int raw_x,
                          int raw_y,
                          int original_width,
                          int original_height,
                          int rotation_degrees) {
    const int x = std::clamp(raw_x, 0, original_width - 1);
    const int y = std::clamp(raw_y, 0, original_height - 1);
    switch (rotation_degrees) {
        case 90:  return {y, original_width - 1 - x};
        case 180: return {original_width - 1 - x, original_height - 1 - y};
        case 270: return {original_height - 1 - y, x};
        default:  return {x, y};
    }
}

void validate_geometry(int w, int h, int rotation) {
    if (w <= 0 || h <= 0 || w > 32767 || h > 32767 ||
        (rotation != 0 && rotation != 90 && rotation != 180 && rotation != 270))
        throw std::invalid_argument("[Touch] Expected positive geometry and 0/90/180/270 degrees.");
}

std::string trim_copy(const std::string& value) {
    size_t begin = 0;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin]))) {
        ++begin;
    }
    size_t end = value.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }
    return value.substr(begin, end - begin);
}

bool parse_int(const std::string& value, int& out) {
    const std::string trimmed = trim_copy(value);
    if (trimmed.empty()) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(trimmed.c_str(), &end, 10);
    if (errno != 0 || end == trimmed.c_str() || *end != '\0') {
        return false;
    }
    out = static_cast<int>(parsed);
    return true;
}

bool parse_positive_int(const std::string& value, int& out) {
    int parsed = 0;
    if (!parse_int(value, parsed) || parsed <= 0) {
        return false;
    }
    out = parsed;
    return true;
}

struct FakeTouchEndpoint {
    std::string bind_ip = "0.0.0.0";
    int port = kFakeTouchDefaultPort;
    int hold_ms = kFakeTouchDefaultHoldMs;
    int stale_ms = kFakeTouchDefaultStaleMs;
};

bool is_default_i2c_spec(const std::string& spec) {
    return spec.empty() || spec.rfind("/dev/", 0) == 0;
}

void apply_fake_touch_endpoint_token(FakeTouchEndpoint& endpoint, const std::string& raw_token) {
    const std::string token = trim_copy(raw_token);
    if (token.empty()) {
        return;
    }

    const size_t eq = token.find('=');
    if (eq != std::string::npos) {
        const std::string key = visiong::to_lower_copy(trim_copy(token.substr(0, eq)));
        const std::string value = trim_copy(token.substr(eq + 1));
        int parsed = 0;
        if (key == "port" && parse_positive_int(value, parsed) && parsed <= 65535) {
            endpoint.port = parsed;
        } else if (key == "bind" && !value.empty()) {
            endpoint.bind_ip = value;
        } else if (key == "hold_ms" && parse_positive_int(value, parsed)) {
            endpoint.hold_ms = parsed;
        } else if (key == "stale_ms" && parse_positive_int(value, parsed)) {
            endpoint.stale_ms = parsed;
        }
        return;
    }

    int parsed_port = 0;
    if (parse_positive_int(token, parsed_port) && parsed_port <= 65535) {
        endpoint.port = parsed_port;
        return;
    }

    const size_t colon = token.rfind(':');
    if (colon != std::string::npos && colon + 1 < token.size()) {
        int port = 0;
        if (parse_positive_int(token.substr(colon + 1), port) && port <= 65535) {
            endpoint.bind_ip = token.substr(0, colon);
            endpoint.port = port;
        }
    }
}

FakeTouchEndpoint parse_fake_touch_endpoint(const std::string& endpoint_spec) {
    FakeTouchEndpoint endpoint;
    const std::string spec = trim_copy(endpoint_spec);
    if (is_default_i2c_spec(spec)) {
        return endpoint;
    }

    std::stringstream ss(spec);
    std::string token;
    bool saw_token = false;
    while (std::getline(ss, token, ',')) {
        saw_token = true;
        apply_fake_touch_endpoint_token(endpoint, token);
    }
    if (!saw_token) {
        apply_fake_touch_endpoint_token(endpoint, spec);
    }
    return endpoint;
}

enum class FakeTouchAction {
    Down,
    Move,
    Up,
    Cancel,
};

struct FakeTouchEvent {
    FakeTouchAction action = FakeTouchAction::Move;
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

bool parse_fake_touch_packet(const char* data, ssize_t len, FakeTouchEvent& event) {
    if (!data || len <= 0) {
        return false;
    }

    const std::string text = trim_copy(std::string(data, static_cast<size_t>(len)));
    std::stringstream ss(text);
    std::vector<std::string> parts;
    std::string part;
    while (std::getline(ss, part, ',')) {
        parts.push_back(trim_copy(part));
    }

    if (parts.size() < 4) {
        return false;
    }
    const std::string header = visiong::to_lower_copy(parts[0]);
    if (header != "faketouch") {
        return false;
    }

    const std::string action = visiong::to_lower_copy(parts[1]);
    if (action == "down") {
        event.action = FakeTouchAction::Down;
    } else if (action == "move") {
        event.action = FakeTouchAction::Move;
    } else if (action == "up") {
        event.action = FakeTouchAction::Up;
    } else if (action == "cancel") {
        event.action = FakeTouchAction::Cancel;
    } else {
        return false;
    }

    if (!parse_int(parts[2], event.x) || !parse_int(parts[3], event.y)) {
        return false;
    }
    if (parts.size() >= 6) {
        parse_positive_int(parts[4], event.width);
        parse_positive_int(parts[5], event.height);
    }
    return true;
}

}  // namespace

struct FT6336U_Touch::Impl {
    bool cancelled = false;
    std::string i2c_bus_path;
    uint8_t device_address = 0;
    int i2c_fd = -1;
    int original_width = 240;
    int original_height = 320;
    int rotation_degrees = 270;
};

struct GT911_Touch::Impl {
    bool cancelled = false;
    std::string i2c_bus_path;
    uint8_t device_address = kGt911DefaultAddress;
    int i2c_fd = -1;
    int original_width = 240;
    int original_height = 320;
    int rotation_degrees = 270;
    int max_x = 480;
    int max_y = 320;
    bool swap_xy = false;
    std::vector<TouchPoint> last;
    std::chrono::steady_clock::time_point last_ready{};
};

struct FakeTouch::Impl {
    bool cancelled = false;
    using Clock = std::chrono::steady_clock;

    int socket_fd = -1;
    std::string bind_ip = "0.0.0.0";
    int port = kFakeTouchDefaultPort;
    int hold_ms = kFakeTouchDefaultHoldMs;
    int stale_ms = kFakeTouchDefaultStaleMs;
    int original_width = 640;
    int original_height = 360;
    int rotation_degrees = 0;
    bool geometry_configured = false;
    bool pressed = false;
    bool release_pending = false;
    bool has_point = false;
    TouchPoint point{0, 0};
    Clock::time_point last_event_at = Clock::now();
    Clock::time_point release_at = Clock::now();
    std::deque<FakeTouchEvent> pending_events;

    void open_socket() {
        socket_fd = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (socket_fd < 0) {
            throw std::runtime_error("[Touch] Fake touch failed to create UDP socket: " +
                                     std::string(std::strerror(errno)));
        }

        int reuse = 1;
        setsockopt(socket_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

        const int flags = fcntl(socket_fd, F_GETFL, 0);
        if (flags >= 0) {
            fcntl(socket_fd, F_SETFL, flags | O_NONBLOCK);
        }

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (bind_ip.empty() || bind_ip == "*" || bind_ip == "0.0.0.0") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
            const std::string bad_ip = bind_ip;
            close_socket();
            throw std::runtime_error("[Touch] Fake touch invalid bind IP: " + bad_ip);
        }

        if (bind(socket_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            const int saved_errno = errno;
            close_socket();
            throw std::runtime_error("[Touch] Fake touch failed to bind UDP " + bind_ip + ":" +
                                     std::to_string(port) + ": " + std::strerror(saved_errno));
        }
    }

    void close_socket() {
        if (socket_fd >= 0) {
            close(socket_fd);
            socket_fd = -1;
        }
    }

    void apply_event(const FakeTouchEvent& event) {
        const auto now = Clock::now();
        cancelled = event.action == FakeTouchAction::Cancel;
        if (!geometry_configured && event.width > 0 && event.height > 0 &&
            event.width <= 32767 && event.height <= 32767) {
            original_width = event.width;
            original_height = event.height;
        }

        const int max_x = std::max(1, original_width) - 1;
        const int max_y = std::max(1, original_height) - 1;
        point.x = std::max(0, std::min(event.x, max_x));
        point.y = std::max(0, std::min(event.y, max_y));
        has_point = true;
        last_event_at = now;

        if (event.action == FakeTouchAction::Cancel) {
            pressed = false;
            release_pending = false;
            return;
        }

        pressed = true;
        if (event.action == FakeTouchAction::Up) {
            if (hold_ms <= 0) {
                pressed = false;
                release_pending = false;
                return;
            }
            release_pending = true;
            release_at = now + std::chrono::milliseconds(std::max(1, hold_ms));
        } else {
            release_pending = false;
        }
    }

    void enqueue_event(const FakeTouchEvent& event) {
        if (event.action == FakeTouchAction::Move &&
            !pending_events.empty() &&
            pending_events.back().action == FakeTouchAction::Move) {
            pending_events.back() = event;
            return;
        }

        constexpr size_t kMaxPendingEvents = 16;
        while (pending_events.size() >= kMaxPendingEvents) {
            auto first_move = std::find_if(pending_events.begin(), pending_events.end(), [](const FakeTouchEvent& item) {
                return item.action == FakeTouchAction::Move;
            });
            if (first_move != pending_events.end()) {
                pending_events.erase(first_move);
            } else {
                pending_events.pop_front();
            }
        }
        pending_events.push_back(event);
    }

    void apply_one_pending_event() {
        if (pending_events.empty()) {
            return;
        }

        FakeTouchEvent event = pending_events.front();
        // A fast swipe can consist of DOWN and UP only. Deliver a final
        // position before lifting so a swipe cannot turn into a button tap.
        if (event.action == FakeTouchAction::Up && pressed && !release_pending && hold_ms <= 0 &&
            (point.x != std::clamp(event.x,0,original_width-1) ||
             point.y != std::clamp(event.y,0,original_height-1))) {
            event.action = FakeTouchAction::Move;
        } else {
            pending_events.pop_front();
        }
        if (!pressed && event.action != FakeTouchAction::Down && event.action != FakeTouchAction::Cancel)
            return; // Ignore a late MOVE/UP after a cancel or lost DOWN.
        apply_event(event);
    }

    void apply_all_pending_events() {
        while (!pending_events.empty()) {
            apply_one_pending_event();
        }
    }

    void update_timeouts() {
        const auto now = Clock::now();
        if (release_pending && now >= release_at) {
            pressed = false;
            release_pending = false;
            return;
        }

        if (pressed && !release_pending && stale_ms > 0 &&
            now - last_event_at > std::chrono::milliseconds(stale_ms)) {
            cancelled = true;
            pressed = false;
        }
    }

    void drain_events() {
        if (socket_fd < 0) {
            return;
        }

        char buffer[256];
        while (true) {
            const ssize_t received = recvfrom(socket_fd, buffer, sizeof(buffer), 0, nullptr, nullptr);
            if (received < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                }
                break;
            }
            if (received == 0) {
                continue;
            }

            FakeTouchEvent event;
            if (parse_fake_touch_packet(buffer, received, event)) {
                enqueue_event(event);
            }
        }
    }

    void refresh_for_read() {
        drain_events();
        apply_one_pending_event();
        update_timeouts();
    }

    void refresh_for_state_query() {
        drain_events();
        apply_all_pending_events();
        update_timeouts();
    }
};

std::unique_ptr<TouchDevice> create_touch_device(const std::string& chip_model,
                                                 const std::string& i2c_bus_path) {
    const std::string model = visiong::to_lower_copy(chip_model);
    if (model == "ft6336u") {
        return std::make_unique<FT6336U_Touch>(i2c_bus_path, 0x38);
    }
    if (model == "gt911") {
        return std::make_unique<GT911_Touch>(i2c_bus_path, kGt911DefaultAddress, 320, 240, false);
    }
    if (model == "fake") {
        return std::make_unique<FakeTouch>(i2c_bus_path);
    }

    std::cerr << "[Touch Factory] Unsupported chip model: " << chip_model << std::endl;
    return nullptr;
}

FakeTouch::FakeTouch(const std::string& endpoint_spec)
    : m_impl(std::make_unique<Impl>()) {
    const FakeTouchEndpoint endpoint = parse_fake_touch_endpoint(endpoint_spec);
    m_impl->bind_ip = endpoint.bind_ip;
    m_impl->port = endpoint.port;
    m_impl->hold_ms = endpoint.hold_ms;
    m_impl->stale_ms = endpoint.stale_ms;
    m_impl->open_socket();
}

FakeTouch::~FakeTouch() {
    release();
}

void FakeTouch::configure_geometry(int original_width,
                                   int original_height,
                                   int rotation_degrees) {
    validate_geometry(original_width, original_height, rotation_degrees);
    m_impl->original_width = std::max(1, original_width);
    m_impl->original_height = std::max(1, original_height);
    m_impl->rotation_degrees = rotation_degrees;
    m_impl->geometry_configured = true;
}

void FakeTouch::release() {
    m_impl->cancelled = true;
    m_impl->pressed = m_impl->has_point = m_impl->release_pending = false;
    m_impl->pending_events.clear();
    m_impl->close_socket();
}

bool FakeTouch::is_pressed() {
    m_impl->refresh_for_state_query();
    return m_impl->pressed;
}

std::vector<TouchPoint> FakeTouch::get_touch_points() {
    std::vector<TouchPoint> points;
    m_impl->refresh_for_read();
    if (!m_impl->pressed || !m_impl->has_point) {
        return points;
    }

    points.push_back(apply_rotation(m_impl->point.x, m_impl->point.y,
                                    m_impl->original_width, m_impl->original_height,
                                    m_impl->rotation_degrees));
    return points;
}

FT6336U_Touch::FT6336U_Touch(const std::string& i2c_bus_path, uint8_t device_address)
    : m_impl(std::make_unique<Impl>()) {
    m_impl->i2c_bus_path = i2c_bus_path;
    m_impl->device_address = device_address;
    configure_geometry(240, 320, 270);

    m_impl->i2c_fd = open(m_impl->i2c_bus_path.c_str(), O_RDWR);
    if (m_impl->i2c_fd < 0) {
        throw std::runtime_error("[Touch] Failed to open I2C bus " + m_impl->i2c_bus_path + ": " +
                                 std::strerror(errno));
    }

    if (ioctl(m_impl->i2c_fd, I2C_SLAVE, m_impl->device_address) < 0) {
        release();
        throw std::runtime_error("[Touch] Failed to set I2C slave address: " +
                                 std::to_string(m_impl->device_address));
    }

    uint8_t vendor_id = 0;
    if (!read_registers_8bit(m_impl->i2c_fd, kFt6336uVendorRegister, &vendor_id, 1)) {
        release();
        throw std::runtime_error("[Touch] Failed to read FT6336U vendor ID.");
    }
    if (vendor_id != kFt6336uVendorId) {
        release();
        throw std::runtime_error("[Touch] Unexpected FT6336U vendor ID: " + std::to_string(vendor_id));
    }

    std::cout << "[Touch] FT6336U initialized on " << m_impl->i2c_bus_path << " (0x" << std::hex
              << static_cast<int>(m_impl->device_address) << std::dec << ")" << std::endl;
}

FT6336U_Touch::~FT6336U_Touch() {
    release();
}

void FT6336U_Touch::configure_geometry(int original_width,
                                       int original_height,
                                       int rotation_degrees) {
    validate_geometry(original_width, original_height, rotation_degrees);
    m_impl->original_width = original_width;
    m_impl->original_height = original_height;
    m_impl->rotation_degrees = rotation_degrees;
}

void FT6336U_Touch::release() {
    m_impl->cancelled = true;
    if (m_impl->i2c_fd >= 0) {
        close(m_impl->i2c_fd);
        m_impl->i2c_fd = -1;
    }
}

bool FT6336U_Touch::is_pressed() {
    return !get_touch_points().empty();
}

std::vector<TouchPoint> FT6336U_Touch::get_touch_points() {
    // Latch count and both point records together. A lift can otherwise
    // occur between the count read and the individual coordinate reads.
    uint8_t report[1 + 2 * 6]{};
    m_impl->cancelled = !read_registers_8bit(m_impl->i2c_fd, kFt6336uTouchCountRegister,
                                            report, sizeof(report));
    const int count = report[0] & 0x0f;
    if (count > 2) m_impl->cancelled = true;
    if (m_impl->cancelled || !count) return {};

    std::vector<TouchPoint> points;
    points.reserve(count);
    for (int i = 0; i < count; ++i) {
        const uint8_t* p = report + 1 + i * 6;
        const int event = p[0] >> 6;
        if (event == 1) continue; // UP
        if (event == 3) {
            m_impl->cancelled = true;
            return {};
        }
        points.push_back(apply_rotation(((p[0] & 15) << 8) | p[1], ((p[2] & 15) << 8) | p[3],
                                        m_impl->original_width, m_impl->original_height,
                                        m_impl->rotation_degrees));
    }
    return points;
}

GT911_Touch::GT911_Touch(const std::string& i2c_bus_path,
                         uint8_t device_address,
                         int max_x,
                         int max_y,
                         bool swap_xy)
    : m_impl(std::make_unique<Impl>()) {
    m_impl->i2c_bus_path = i2c_bus_path;
    m_impl->device_address = device_address;
    m_impl->max_x = max_x > 0 ? max_x : 480;
    m_impl->max_y = max_y > 0 ? max_y : 320;
    m_impl->swap_xy = swap_xy;
    configure_geometry(m_impl->max_x, m_impl->max_y, 0);

    m_impl->i2c_fd = open(m_impl->i2c_bus_path.c_str(), O_RDWR);
    if (m_impl->i2c_fd < 0) {
        throw std::runtime_error("[Touch] GT911 failed to open I2C bus " + m_impl->i2c_bus_path + ": " +
                                 std::strerror(errno));
    }

    if (ioctl(m_impl->i2c_fd, I2C_SLAVE, m_impl->device_address) < 0) {
        release();
        throw std::runtime_error("[Touch] GT911 failed to set I2C slave address: " +
                                 std::to_string(m_impl->device_address));
    }

    uint8_t config_version = 0;
    if (!read_registers_16bit(m_impl->i2c_fd, kGt911ConfigVersion, &config_version, 1)) {
        release();
        std::ostringstream message;
        message << "[Touch] GT911 not responding at address 0x" << std::hex
                << int(m_impl->device_address) << " on " << m_impl->i2c_bus_path;
        throw std::runtime_error(message.str());
    }

    std::cout << "[Touch] GT911 initialized on " << m_impl->i2c_bus_path << " (0x" << std::hex
              << static_cast<int>(m_impl->device_address) << std::dec << ", config v"
              << static_cast<int>(config_version) << ", max " << m_impl->max_x << "x" << m_impl->max_y
              << ")" << std::endl;
}

GT911_Touch::~GT911_Touch() {
    release();
}

void GT911_Touch::configure_geometry(int original_width,
                                     int original_height,
                                     int rotation_degrees) {
    validate_geometry(original_width, original_height, rotation_degrees);
    m_impl->original_width = original_width;
    m_impl->original_height = original_height;
    m_impl->rotation_degrees = rotation_degrees;
}

void GT911_Touch::release() {
    m_impl->cancelled = true;
    if (m_impl->i2c_fd >= 0) {
        close(m_impl->i2c_fd);
        m_impl->i2c_fd = -1;
    }
}

bool GT911_Touch::is_pressed() {
    return !get_touch_points().empty();
}

std::vector<TouchPoint> GT911_Touch::get_touch_points() {
    using Clock = std::chrono::steady_clock;
    const auto now = Clock::now();
    auto cancel = [&]() -> std::vector<TouchPoint> {
        m_impl->last.clear();
        m_impl->cancelled = true;
        return {};
    };
    uint8_t status = 0;
    if (!read_registers_16bit(m_impl->i2c_fd, kGt911StatusRegister, &status, 1))
        return cancel();

    // Bit 7 means a fresh report. Polling faster than the sensor must not
    // synthesize a release between reports. Bound retention on a stalled bus.
    if (!(status & 0x80)) {
        if (!m_impl->last.empty() && now - m_impl->last_ready > std::chrono::milliseconds(160))
            return cancel();
        return m_impl->last;
    }
    const int count = status & 15;
    uint8_t data[kGt911MaxTouchPoints * kGt911PointSize]{};
    const bool valid = count <= kGt911MaxTouchPoints && (!count ||
        read_registers_16bit(m_impl->i2c_fd, kGt911Point1Register, data, count * kGt911PointSize));
    // A zero-contact report also needs acknowledgement.
    if (!write_register_16bit(m_impl->i2c_fd, kGt911StatusRegister, 0) || !valid)
        return cancel();
    m_impl->cancelled = false;
    m_impl->last_ready = now;
    auto& points = m_impl->last;
    points.clear();
    for (int i = 0; i < count; ++i) {
        const uint8_t* buf = data + i * kGt911PointSize;
        const int raw_x = buf[1] | (buf[2] << 8);
        const int raw_y = buf[3] | (buf[4] << 8);
        int display_x = 0;
        int display_y = 0;
        if (m_impl->swap_xy) {
            display_x = (raw_y * m_impl->original_width) / m_impl->max_y;
            display_y = (raw_x * m_impl->original_height) / m_impl->max_x;
        } else {
            display_x = (raw_x * m_impl->original_width) / m_impl->max_x;
            display_y = (raw_y * m_impl->original_height) / m_impl->max_y;
        }

        int clamped_x = std::max(0, std::min(display_x, m_impl->original_width - 1));
        int clamped_y = std::max(0, std::min(display_y, m_impl->original_height - 1));

        points.push_back(apply_rotation(clamped_x, clamped_y,
                                        m_impl->original_width, m_impl->original_height,
                                        m_impl->rotation_degrees));
    }

    return points;
}

bool TouchDevice::sample_cancelled() const {
    if (auto* p = dynamic_cast<const GT911_Touch*>(this)) return p->m_impl->cancelled;
    if (auto* p = dynamic_cast<const FT6336U_Touch*>(this)) return p->m_impl->cancelled;
    if (auto* p = dynamic_cast<const FakeTouch*>(this)) return p->m_impl->cancelled;
    return false;
}
