#pragma once
#include "camera.hpp"
#include <fstream>
#include <string>

// Totals for the recording loop, excluding camera startup and warm-up.
struct RecordingStats {
    double captureMs = 0, validationMs = 0, writeMs = 0, elapsedMs = 0;
    std::uint64_t missing = 0;
    std::size_t nonIncreasing = 0;
};

// The caller starts and stops the source. A limit also allows live cameras.
std::size_t recordFrames(Camera& source, const std::string& path, std::size_t limit,
                         RecordingStats* stats = nullptr);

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
