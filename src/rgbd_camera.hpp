#pragma once
#include "camera.hpp"
#include <opencv2/core.hpp>

struct RgbdFrame {
    DepthFrame depth;
    cv::Mat bgr;
    std::int64_t depthUs, colorUs;  // Microseconds on the same device clock.
};

class RgbdCamera {
public:
    virtual ~RgbdCamera() = default;
    virtual RgbdFrame capture() = 0;
};

// Opening starts the stream. Destroying the camera stops it.
std::unique_ptr<RgbdCamera> openRgbdCamera(bool withGyro);
