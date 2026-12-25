#pragma once
#include "camera.hpp"
#include <memory>

namespace dai { class ImgFrame; class StereoDepthConfig; }

DepthFrame convertOakFrame(dai::ImgFrame& image);
enum class SubpixelMode { Preset, Off, ThreeBits };
void configureSubpixel(dai::StereoDepthConfig& config, SubpixelMode mode);
std::unique_ptr<Camera> makeOakCamera(SubpixelMode mode = SubpixelMode::Preset);
