#pragma once
#include <cstdint>
#include <optional>
#include <vector>

struct Intrinsics {
    double fx, fy, cx, cy;  // Focal lengths and optical center in output pixels.
};

struct DepthFrame {
    std::uint64_t sequence;
    int width, height;
    Intrinsics intrinsics;
    std::vector<double> meters;  // Owned, row-major forward depth. Zero means invalid.
    // Live only. Right-positive change since the preceding delivered frame.
    std::optional<double> yawRadians = std::nullopt;
};

class Camera {
public:
    virtual ~Camera() = default;
    virtual void start() = 0;
    // A frame stays valid after the next capture. Empty means end of stream.
    // Throw on errors, including capture before start or after stop.
    virtual std::optional<DepthFrame> capture() = 0;
    virtual void stop() noexcept = 0;  // Safe to repeat.
};
