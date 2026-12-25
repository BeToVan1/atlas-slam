#pragma once
#include "camera.hpp"
#include <memory>

namespace dai { class ImgFrame; class StereoDepthConfig; }

DepthFrame convertOakFrame(dai::ImgFrame& image);
enum class SubpixelMode { Preset, Off, ThreeBits };
inline constexpr auto defaultOakSubpixel = SubpixelMode::Off;
void configureSubpixel(dai::StereoDepthConfig& config, SubpixelMode mode);
struct OakOptions {
    SubpixelMode subpixel = defaultOakSubpixel;
    int decimation = 2;
};
void configureDecimation(dai::StereoDepthConfig& config, int factor);
std::unique_ptr<Camera> makeOakCamera(OakOptions options = {});
