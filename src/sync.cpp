#include "oak_camera.hpp"
#include "sensor_timing.hpp"
#include <depthai/depthai.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <thread>

using namespace std::chrono;

int main() try {
    if (dai::Device::getAllAvailableDevices().empty())
        throw std::runtime_error("No available OAK. Close other camera programs and check USB.");

    dai::Pipeline pipeline;
    auto device = pipeline.getDefaultDevice();
    if (!device) throw std::runtime_error("Cannot open the OAK.");
    const auto model = device->getConnectedIMU();
    std::cout << "Connected IMU: " << model << std::endl;
    if (model.empty() || model == "NONE") throw std::runtime_error("No IMU reported.");

    // Match the live mapper's default stereo settings.
    auto stereo = pipeline.create<dai::node::StereoDepth>()->build(true);
    stereo->initialConfig->setDepthUnit(dai::DepthUnit::MILLIMETER);
    stereo->setLeftRightCheck(true);
    configureSubpixel(*stereo->initialConfig, SubpixelMode::Off);
    configureDepthFilters(*stereo->initialConfig, FilterMode::Off);
    configureDecimation(*stereo->initialConfig, 1);
    auto depthQueue = stereo->depth.createOutputQueue(16, false);

    auto imu = pipeline.create<dai::node::IMU>();
    imu->enableIMUSensor(dai::IMUSensor::GYROSCOPE_RAW, 100);
    imu->setBatchReportThreshold(1);
    imu->setMaxBatchReports(10);
    auto imuQueue = imu->out.createOutputQueue(100, false);

    std::filesystem::create_directories("recordings");
    const auto id = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
    const auto path = "recordings/sync_" + std::to_string(id) + ".csv";
    std::ofstream log;
    log.exceptions(std::ios::failbit | std::ios::badbit);
    log.open(path);
    log << "sensor,sequence,device_seconds,x_rad_s,y_rad_s,z_rad_s\n" << std::fixed << std::setprecision(9);
    std::vector<atlas::SensorStamp> depth, gyro;
    pipeline.start();
    std::cout << "Capturing depth timestamps and gyro rates for 12 seconds..." << std::endl;
    const auto deadline = steady_clock::now() + seconds(12);
    while (steady_clock::now() < deadline) {
        // Drain each queue independently. USB delivery order is not measurement order.
        for (const auto& frame : depthQueue->tryGetAll<dai::ImgFrame>()) {
            const double t = duration<double>(frame->getTimestampDevice().time_since_epoch()).count();
            depth.push_back({frame->getSequenceNum(), t});
            log << "depth," << frame->getSequenceNum() << ',' << t << ",,,\n";
        }
        for (const auto& batch : imuQueue->tryGetAll<dai::IMUData>()) {
            for (const auto& packet : batch->packets) {
                const auto& g = packet.gyroscope;
                const double t = duration<double>(g.getTimestampDevice().time_since_epoch()).count();
                gyro.push_back({g.sequence, t});
                log << "gyro," << g.sequence << ',' << t << ',' << g.x << ',' << g.y << ',' << g.z << '\n';
            }
        }
        std::this_thread::sleep_for(milliseconds(2));
    }
    log.close();
    std::cout << "Saved " << depth.size() << " depth timestamps and " << gyro.size()
              << " gyro samples to " << path << std::endl;
    const auto report = atlas::checkTiming(depth, gyro);
    std::cout << std::fixed << std::setprecision(2);
    auto print = [](const char* name, const atlas::StreamStats& s) {
        std::cout << name << ": " << s.hz << " Hz, missing " << s.missing
                  << ", largest gap " << s.maxGap * 1000 << " ms\n";
    };
    print("Depth", report.depth);
    print("Gyro", report.gyro);
    const double percent = 100.0 * report.covered / depth.size();
    std::cout << "Overlap: " << report.overlap << " s. Gyro coverage: " << percent << "%\n";
    // Diagnostic thresholds allow startup skew. They do not certify physical alignment.
    if (report.overlap < 8 || percent < 95)
        throw std::runtime_error("Insufficient overlapping timestamps. Inspect the CSV.");
    std::cout << "Timestamp overlap check passed.\n";
} catch (const std::exception& e) {
    std::cerr << "Timing check failed: " << e.what() << '\n';
    return 1;
}
