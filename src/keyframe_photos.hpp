#pragma once
#include <opencv2/imgcodecs.hpp>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace atlas {
// Both pose refinement and fusion must pair a depth record with the same photo.
class KeyframePhotos {
    std::filesystem::path folder;
    std::ifstream index;

public:
    explicit KeyframePhotos(const std::filesystem::path& path)
        : folder(path), index(folder / "frames.csv") {
        std::string line;
        if (!std::getline(index, line) || line != "room_index,depth_sequence,depth_us,color_us,color_file")
            throw std::runtime_error("Expected the recorder's frames.csv");
    }

    cv::Mat next(int i, std::uint64_t sequence, int width, int height) {
        const auto name = "color_" + std::to_string(i) + ".png";
        std::string line;
        if (!std::getline(index, line)) throw std::runtime_error("Missing keyframe index row");
        std::istringstream row(line);
        std::string id, seq, depthUs, colorUs, photo;
        if (!std::getline(row, id, ',') || !std::getline(row, seq, ',') ||
            !std::getline(row, depthUs, ',') || !std::getline(row, colorUs, ',') ||
            !std::getline(row, photo) || id != std::to_string(i) ||
            seq != std::to_string(sequence) || photo != name)
            throw std::runtime_error("Keyframe index does not match depth.room");
        auto bgr = cv::imread((folder / name).string());
        if (bgr.size() != cv::Size(width, height)) throw std::runtime_error("Missing or invalid " + name);
        return bgr;
    }

    void finish() {
        std::string line;
        if (std::getline(index, line)) throw std::runtime_error("Unexpected extra keyframe row");
    }
};
}
