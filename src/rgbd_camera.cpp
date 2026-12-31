#include "rgbd_camera.hpp"
#include "oak_camera.hpp"
#include "oak_gyro.hpp"

namespace {
class OakRgbd final : public RgbdCamera {
    const bool withGyro;
    std::unique_ptr<dai::Pipeline> pipeline;
    OakGyro imu;
    std::shared_ptr<dai::MessageQueue> pairs;

    std::shared_ptr<dai::MessageGroup> nextPair() {
        bool timeout = false;
        auto group = pairs->get<dai::MessageGroup>(std::chrono::seconds(5), timeout);
        if (timeout || !group) throw std::runtime_error("Timed out waiting for synchronized RGB and depth.");
        return group;
    }

public:
    explicit OakRgbd(bool withGyro) : withGyro(withGyro) {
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
        if (withGyro) imu.configure(*pipeline);
        pipeline->start();
        for (int i = 0; i < 30; ++i) nextPair(); // Let auto-exposure settle.
        if (withGyro) {
            imu.calibrate(std::cerr);
            pairs->tryGetAll<dai::MessageGroup>();
        }
    }

    RgbdFrame capture() override {
        auto group = nextPair();
        auto depth = group->get<dai::ImgFrame>("depth");
        auto color = group->get<dai::ImgFrame>("color");
        if (!color || !depth) throw std::runtime_error("Incomplete synchronized pair.");
        auto frame = convertAlignedOakFrame(*depth, *color);
        if (withGyro) imu.attach(frame, *depth);
        auto bgr = color->getCvFrame();
        if (bgr.type() != CV_8UC3 || bgr.size() != cv::Size(frame.width, frame.height))
            throw std::runtime_error("Unexpected color frame format.");
        auto deviceUs = [](const dai::ImgFrame& image) {
            return std::chrono::duration_cast<std::chrono::microseconds>(
                image.getTimestampDevice().time_since_epoch()).count();
        };
        return {std::move(frame), std::move(bgr), deviceUs(*depth), deviceUs(*color)};
    }
};
}

std::unique_ptr<RgbdCamera> openRgbdCamera(bool withGyro) {
    return std::make_unique<OakRgbd>(withGyro);
}
