#include "rgbd_camera.hpp"
#include "recording.hpp"
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
// One stationary burst. Keep the color image paired with the first recorded depth
// frame so atlas_surface and the color viewer share the same reference pose.
class SnapshotCamera final : public Camera {
    std::unique_ptr<RgbdCamera> camera;
    cv::Mat firstColor;

public:
    void start() override {
        stop();
        firstColor.release();
        camera = openRgbdCamera(false);
    }

    std::optional<DepthFrame> capture() override {
        if (!camera) throw std::logic_error("Snapshot camera is stopped.");
        auto pair = camera->capture();
        if (firstColor.empty()) {
            firstColor = std::move(pair.bgr);
            std::cout << "Color minus depth time (ms) " << (pair.colorUs - pair.depthUs) / 1000.0 << '\n';
        }
        return std::move(pair.depth);
    }

    void stop() noexcept override { camera.reset(); }

    void saveColor(const std::filesystem::path& path) const {
        if (firstColor.empty() || !cv::imwrite(path.string(), firstColor))
            throw std::runtime_error("Could not save color image.");
    }
};
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("Usage: atlas_color NEW_DIRECTORY");
    const std::filesystem::path folder(argv[1]);
    if (std::filesystem::exists(folder)) throw std::runtime_error("Choose a new capture directory.");
    std::cout << "Keep the camera and scene still until capture finishes." << std::endl;
    SnapshotCamera camera;
    camera.start();
    if (!std::filesystem::create_directories(folder)) throw std::runtime_error("Cannot create capture directory.");
    recordFrames(camera, (folder / "depth.atlas").string(), 9);
    camera.stop();
    camera.saveColor(folder / "color.png");
    std::cout << "Saved 9 depth frames and one aligned color photo in " << folder << '\n';
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
