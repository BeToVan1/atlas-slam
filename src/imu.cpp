#include <depthai/depthai.hpp>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>

using namespace std::chrono;
using Seconds = duration<double>;

int main() try {
    if (dai::Device::getAllAvailableDevices().empty())
        throw std::runtime_error("No available OAK. Close other camera programs and check USB.");

    dai::Pipeline pipeline;
    auto device = pipeline.getDefaultDevice();
    if (!device) throw std::runtime_error("Cannot open the OAK.");
    const auto model = device->getConnectedIMU();
    std::cout << "Connected IMU: " << model << std::endl;
    if (model.empty() || model == "NONE")
        throw std::runtime_error("Device reports no IMU.");

    auto imu = pipeline.create<dai::node::IMU>();
    imu->enableIMUSensor(dai::IMUSensor::GYROSCOPE_RAW, 100);
    imu->setBatchReportThreshold(1);
    imu->setMaxBatchReports(10);
    auto queue = imu->out.createOutputQueue(100, false);

    std::filesystem::create_directories("recordings");
    const auto id = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
    const auto path = "recordings/gyro_" + std::to_string(id) + ".csv";
    std::ofstream log;
    log.exceptions(std::ios::failbit | std::ios::badbit);
    log.open(path);
    log << "sequence,seconds,x_rad_s,y_rad_s,z_rad_s\n" << std::setprecision(10);
    std::cout << "Saving " << path << ". Keep the camera level and still." << std::endl;
    pipeline.start();

    // Use device time for measurements. Host time only guards against a stalled stream.
    std::optional<steady_clock::time_point> first;
    const auto deadline = steady_clock::now() + seconds(30);
    int samples = 0, nextSecond = 0;
    double elapsed = 0;
    while (elapsed < 20) {
        if (steady_clock::now() > deadline) throw std::runtime_error("Gyro clock stalled.");
        bool timeout = false;
        auto data = queue->get<dai::IMUData>(seconds(3), timeout);
        if (timeout || !data) throw std::runtime_error("No gyro data received.");
        for (const auto& packet : data->packets) {
            const auto& g = packet.gyroscope;
            const auto stamp = g.getTimestampDevice();
            if (!first) first = stamp;
            const double t = Seconds(stamp - *first).count();
            if (samples && t <= elapsed) throw std::runtime_error("Non-increasing gyro timestamp.");
            if (!std::isfinite(g.x) || !std::isfinite(g.y) || !std::isfinite(g.z))
                throw std::runtime_error("Invalid gyro sample.");
            elapsed = t;
            log << g.sequence << ',' << t << ',' << g.x << ',' << g.y << ',' << g.z << '\n';
            ++samples;
            if (t >= nextSecond) {
                const char* cue = t < 5 ? "HOLD STILL" : t < 15 ? "TURN RIGHT slowly" : "HOLD STILL";
                std::cout << int(t) << " s  " << cue << "  XYZ rad/s: " << std::fixed
                          << std::setprecision(4) << g.x << ' ' << g.y << ' ' << g.z << std::endl;
                nextSecond = int(t) + 1;
            }
            if (t >= 20) break;
        }
    }
    log.close();
    std::cout << "Saved " << samples << " samples at " << (samples - 1) / elapsed
              << " Hz to " << path << std::endl;
} catch (const std::exception& e) {
    std::cerr << "IMU check failed: " << e.what() << '\n';
    return 1;
}
