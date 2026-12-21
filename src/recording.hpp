#pragma once
#include "camera.hpp"
#include <fstream>
#include <string>

// The caller starts and stops the source. A limit also allows live cameras.
std::size_t recordFrames(Camera& source, const std::string& path, std::size_t limit);

class PlaybackCamera final : public Camera {
public:
    explicit PlaybackCamera(const std::string& path) : path(path) {}
    void start() override;
    std::optional<DepthFrame> capture() override;
    void stop() noexcept override;

private:
    std::string path;
    std::ifstream input;
    bool finished = false;
};
