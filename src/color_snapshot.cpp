#include "oak_camera.hpp"
#include "recording.hpp"
#include <depthai/depthai.hpp>
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
// One stationary burst. Keep the color image paired with the first recorded depth
// frame so atlas_surface and the color viewer share the same reference pose.
class SnapshotCamera final : public Camera {
    std::unique_ptr<dai::Pipeline> pipeline;
    std::shared_ptr<dai::MessageQueue> pairs;
    cv::Mat firstColor;

    std::shared_ptr<dai::MessageGroup> nextPair() {
        bool timeout = false;
        auto group = pairs->get<dai::MessageGroup>(std::chrono::seconds(5), timeout);
        if (timeout || !group) throw std::runtime_error("Timed out waiting for synchronized RGB and depth.");
        return group;
    }

public:
    void start() override {
        stop();
        firstColor.release();
        if (dai::Device::getAllAvailableDevices().empty())
            throw std::runtime_error("Connect the OAK-D Lite and close other camera viewers.");
        pipeline = std::make_unique<dai::Pipeline>();
        if (pipeline->getDefaultDevice()->getPlatform() != dai::Platform::RVC2)
            throw std::runtime_error("This color preview requires an RVC2 camera such as the OAK-D Lite.");

        using Socket = dai::CameraBoardSocket;
        const auto size = std::make_pair(640, 400);
        constexpr float fps = 30;
        auto rgb = pipeline->create<dai::node::Camera>()->build(Socket::CAM_A);
        auto left = pipeline->create<dai::node::Camera>()->build(Socket::CAM_B);
        auto right = pipeline->create<dai::node::Camera>()->build(Socket::CAM_C);
        auto stereo = pipeline->create<dai::node::StereoDepth>();
        stereo->setLeftRightCheck(true);
        auto& config = *stereo->initialConfig;
        config.setDepthUnit(dai::DepthUnit::MILLIMETER);
        configureSubpixel(config, SubpixelMode::ThreeBits);
        configureDecimation(config, 1);
        configureDepthFilters(config, FilterMode::Off);

        const auto crop = dai::ImgResizeMode::CROP;
        left->requestOutput(size, std::nullopt, crop, fps)->link(stereo->left);
        right->requestOutput(size, std::nullopt, crop, fps)->link(stereo->right);
        auto color = rgb->requestOutput(size, dai::ImgFrame::Type::NV12, crop, fps, true);
        color->link(stereo->inputAlignTo);

        auto sync = pipeline->create<dai::node::Sync>();
        sync->setSyncThreshold(colorSyncLimit);
        color->link(sync->inputs["color"]);
        stereo->depth.link(sync->inputs["depth"]);
        pairs = sync->out.createOutputQueue(2, false);
        pipeline->start();
        for (int i = 0; i < 30; ++i) nextPair(); // Let auto-exposure settle.
    }

    std::optional<DepthFrame> capture() override {
        if (!pairs) throw std::logic_error("Snapshot camera is stopped.");
        auto group = nextPair();
        auto depth = group->get<dai::ImgFrame>("depth");
        auto color = group->get<dai::ImgFrame>("color");
        if (!color || !depth) throw std::runtime_error("Incomplete synchronized pair.");
        auto frame = convertAlignedOakFrame(*depth, *color);
        if (firstColor.empty()) {
            firstColor = color->getCvFrame();
            if (firstColor.type() != CV_8UC3 || firstColor.size() != cv::Size(frame.width, frame.height))
                throw std::runtime_error("Unexpected color frame format.");
            const auto offset = color->getTimestampDevice() - depth->getTimestampDevice();
            std::cout << "Color minus depth time (ms) " << std::chrono::duration<double, std::milli>(offset).count() << '\n';
        }
        return frame;
    }

    void stop() noexcept override {
        pairs.reset();
        pipeline.reset();
    }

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
