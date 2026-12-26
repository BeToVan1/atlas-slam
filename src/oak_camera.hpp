#pragma once
#include "camera.hpp"
#include <memory>

namespace dai { class ImgFrame; class StereoDepthConfig; }

DepthFrame convertOakFrame(dai::ImgFrame& image);
enum class SubpixelMode { Preset, Off, ThreeBits };
inline constexpr auto defaultOakSubpixel = SubpixelMode::Off;
void configureSubpixel(dai::StereoDepthConfig& config, SubpixelMode mode);
struct OakCaptureStats {
    double waitMs = 0;
    double conversionMs = 0;
};

enum class FilterMode { Preset, Off, Median, Speckle, Spatial, Temporal, MedianSpeckle };

struct OakOptions {
    SubpixelMode subpixel = defaultOakSubpixel;
    int decimation = 2;
    FilterMode filters = FilterMode::Preset;
    // Optional recording diagnostics. The caller owns these totals until stop().
    OakCaptureStats* stats = nullptr;
    bool liveYaw = false;
};
void configureDepthFilters(dai::StereoDepthConfig& config, FilterMode mode);
void configureDecimation(dai::StereoDepthConfig& config, int factor);
std::unique_ptr<Camera> makeOakCamera(OakOptions options = {});
