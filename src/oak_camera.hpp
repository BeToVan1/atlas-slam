#pragma once
#include "camera.hpp"
#include <memory>

namespace dai { class ImgFrame; }

DepthFrame convertOakFrame(dai::ImgFrame& image);
std::unique_ptr<Camera> makeOakCamera();
