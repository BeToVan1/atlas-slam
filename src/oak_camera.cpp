#include "oak_camera.hpp"
#include <depthai/depthai.hpp>
#include "depth_warmup.hpp"
#include "live_yaw.hpp"
#include <iostream>
#include <chrono>
#include <cmath>
#include <stdexcept>

static DepthFrame convertDepth(dai::ImgFrame& image, dai::ImgFrame& reference) {
    if (image.getType() != dai::ImgFrame::Type::RAW16)
        throw std::runtime_error("Expected 16-bit OAK depth.");

    const auto k = reference.getTransformation().getIntrinsicMatrix();
    Intrinsics lens{k[0][0], k[1][1], k[0][2], k[1][2]};
    // An uncalibrated SDK frame can carry the identity matrix.
    if (!(lens.fx > 1 && lens.fy > 1) || !std::isfinite(lens.fx) ||
        !std::isfinite(lens.fy) || !std::isfinite(lens.cx) || !std::isfinite(lens.cy))
        throw std::runtime_error("Missing or invalid OAK calibration.");

    const auto pixels = image.getFrame(); // Borrowed view, valid while image lives.
    if (pixels.empty() || pixels.type() != CV_16UC1)
        throw std::runtime_error("Invalid OAK depth image.");
    DepthFrame frame{static_cast<std::uint64_t>(image.getSequenceNum()),
                     pixels.cols, pixels.rows, lens, {}};
    // The image size is known. Fill the owned buffer directly, respecting row stride.
    frame.meters.resize(pixels.total());
    auto* dest = frame.meters.data();
    for (int y = 0; y < pixels.rows; ++y) {
        const auto* row = pixels.ptr<std::uint16_t>(y);
        for (int x = 0; x < pixels.cols; ++x)
            *dest++ = row[x] / 1000.0;
    }
    return frame;
}

DepthFrame convertOakFrame(dai::ImgFrame& image) {
    return convertDepth(image, image);
}

DepthFrame convertAlignedOakFrame(dai::ImgFrame& depth, dai::ImgFrame& color) {
    if (depth.getWidth() != color.getWidth() || depth.getHeight() != color.getHeight())
        throw std::runtime_error("Color and aligned depth have different image sizes.");
    if (std::chrono::abs(color.getTimestampDevice() - depth.getTimestampDevice()) > colorSyncLimit)
        throw std::runtime_error("Color and depth are too far apart in time.");
    // StereoDepth has reprojected the samples onto the undistorted color pixel grid.
    return convertDepth(depth, color);
}

void configureSubpixel(dai::StereoDepthConfig& config, SubpixelMode mode) {
    if (mode == SubpixelMode::Preset) return;
    config.setSubpixel(mode == SubpixelMode::ThreeBits);
    if (mode == SubpixelMode::ThreeBits) config.setSubpixelFractionalBits(3);
}

// Isolate the post-decimation filters without changing stereo matching or resolution.
void configureDepthFilters(dai::StereoDepthConfig& config, FilterMode mode) {
    if (mode == FilterMode::Preset) return;
    using Median = dai::StereoDepthConfig::MedianFilter;
    const bool combined = mode == FilterMode::MedianSpeckle;
    const bool median = mode == FilterMode::Median || combined;
    config.setMedianFilter(median ? Median::KERNEL_7x7 : Median::MEDIAN_OFF);
    config.postProcessing.speckleFilter.enable = mode == FilterMode::Speckle || combined;
    config.postProcessing.spatialFilter.enable = mode == FilterMode::Spatial;
    config.postProcessing.temporalFilter.enable = mode == FilterMode::Temporal;
}

void configureDecimation(dai::StereoDepthConfig& config, int factor) {
    if (factor != 1 && factor != 2)
        throw std::invalid_argument("Expected decimation factor 1 or 2.");
    config.postProcessing.decimationFilter.decimationFactor = factor;
}

namespace {
class OakCamera final : public Camera {
    const OakOptions options;
    std::unique_ptr<dai::Pipeline> pipeline;
    std::shared_ptr<dai::MessageQueue> depth, gyro;
    atlas::LiveYaw yaw;

    void readGyro() {
        bool timeout = false;
        auto batch = gyro->get<dai::IMUData>(std::chrono::milliseconds(500), timeout);
        if (timeout || !batch) throw std::runtime_error("No OAK gyro data received.");
        for (const auto& packet : batch->packets) {
            const auto& g = packet.gyroscope;
            const double t = std::chrono::duration<double>(g.getTimestampDevice().time_since_epoch()).count();
            yaw.push({g.sequence, t}, {g.x, g.y, g.z}, std::cerr);
        }
    }
public:
    explicit OakCamera(OakOptions options) : options(options) {}

    void start() override {
        stop();
        if (dai::Device::getAllAvailableDevices().empty())
            throw std::runtime_error("No available OAK camera. Use --preview for simulation.");

        auto next = std::make_unique<dai::Pipeline>();
        auto stereo = next->create<dai::node::StereoDepth>()->build(true);
        stereo->initialConfig->setDepthUnit(dai::DepthUnit::MILLIMETER);
        stereo->setLeftRightCheck(true);
        auto& config = *stereo->initialConfig;
        configureSubpixel(config, options.subpixel);
        configureDecimation(config, options.decimation);
        configureDepthFilters(config, options.filters);
        // Recording status belongs on stdout. Keep preview output separate.
        auto& log = options.stats ? std::cout : std::cerr;
        const auto& post = config.postProcessing;
        log << "OAK filters: median=" << (config.getMedianFilter() != dai::StereoDepthConfig::MedianFilter::MEDIAN_OFF)
            << " speckle=" << post.speckleFilter.enable << " spatial=" << post.spatialFilter.enable
            << " temporal=" << post.temporalFilter.enable << '\n';
        log << "OAK decimation factor: " << options.decimation << '\n';
        log << "OAK subpixel configuration: ";
        if (config.getSubpixel())
            log << config.getSubpixelFractionalBits() << " fractional bits\n";
        else
            log << "off\n";
        auto output = stereo->depth.createOutputQueue(1, false);
        std::shared_ptr<dai::MessageQueue> imuOutput;
        if (options.liveYaw) {
            auto device = next->getDefaultDevice();
            if (!device || device->getConnectedIMU().empty() || device->getConnectedIMU() == "NONE")
                throw std::runtime_error("Live keyframe mapping requires an OAK gyro.");
            auto imu = next->create<dai::node::IMU>();
            imu->enableIMUSensor(dai::IMUSensor::GYROSCOPE_RAW, 100);
            imu->setBatchReportThreshold(1);
            imu->setMaxBatchReports(10);
            imuOutput = imu->out.createOutputQueue(100, false);
        }
        next->start();
        pipeline = std::move(next);
        depth = std::move(output);
        try {
            if (options.stats) {
                if (auto device = pipeline->getDefaultDevice())
                    log << "OAK USB speed: " << device->getUsbSpeed() << '\n';
            }
            const auto warmup = warmUpDepth(*this);
            if (options.stats) *options.stats = {}; // Exclude warm-up, like recordFrames.
            log << "OAK warm-up consumed " << warmup.consumed << " frames. "
                      << (warmup.ready ? "Depth coverage ready."
                                       : "Low coverage. Continuing without stable coverage.")
                      << '\n';
            if (imuOutput) {
                gyro = std::move(imuOutput);
                gyro->tryGetAll<dai::IMUData>();  // Discard the warm-up backlog.
                log << "ATLAS_STATUS Keep the camera supported and still for 5 seconds (1/3).\n";
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
                while (!yaw.ready()) {
                    if (std::chrono::steady_clock::now() >= deadline)
                        throw std::runtime_error("OAK gyro calibration timed out.");
                    readGyro();
                }
                depth->tryGetAll<dai::ImgFrame>();
            }
        } catch (...) {
            stop();
            throw;
        }
    }

    std::optional<DepthFrame> capture() override {
        if (!depth) throw std::logic_error("OAK camera is not running.");
        using Clock = std::chrono::steady_clock;
        using Milliseconds = std::chrono::duration<double, std::milli>;
        const auto start = Clock::now();
        bool timeout = false;
        auto image = depth->get<dai::ImgFrame>(std::chrono::seconds(5), timeout);
        if (timeout || !image) throw std::runtime_error("No OAK depth frame received.");
        const auto received = Clock::now();
        auto frame = convertOakFrame(*image);
        if (gyro) {
            const double t = std::chrono::duration<double>(image->getTimestampDevice().time_since_epoch()).count();
            while (!yaw.covers(t)) {
                if (Clock::now() - received > std::chrono::seconds(1))
                    throw std::runtime_error("OAK gyro and depth clocks are out of sync.");
                readGyro();
            }
            frame.yawRadians = yaw.atDepth(t);
            frame.gyro = std::make_shared<const atlas::GyroWindow>(yaw.snapshot());
        }
        if (options.stats) {
            options.stats->waitMs += Milliseconds(received - start).count();
            options.stats->conversionMs += Milliseconds(Clock::now() - received).count();
        }
        return frame;
    }

    void stop() noexcept override {
        gyro.reset();
        yaw = {};
        depth.reset();
        pipeline.reset();
    }
};
}

std::unique_ptr<Camera> makeOakCamera(OakOptions options) {
    return std::make_unique<OakCamera>(options);
}
