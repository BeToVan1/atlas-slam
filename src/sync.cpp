#include "sync_options.hpp"
#include "gyro_calibration.hpp"
#include <sstream>
#ifdef ATLAS_WITH_OPEN3D
#include "compare_turn.hpp"
#endif
#include <depthai/depthai.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>

using namespace std::chrono;

int main(int argc, char** argv) try {
    const auto options = atlas::parseSyncOptions(argc, argv);
    const bool compare = options.compare();
    const bool stationary = options.experiment == "--stationary";
    const bool forward = options.experiment == "--forward";
#ifndef ATLAS_WITH_OPEN3D
    if (compare) throw std::invalid_argument("Use the combined DepthAI and Open3D build for tracker comparisons.");
#else
    std::vector<atlas::TimedScan> scans;
#endif
    std::vector<atlas::Rates> rates;
    const bool timed = !options.experiment.empty();
    if (dai::Device::getAllAvailableDevices().empty())
        throw std::runtime_error("No available OAK. Close other camera programs and check USB.");

    dai::Pipeline pipeline;
    auto device = pipeline.getDefaultDevice();
    if (!device) throw std::runtime_error("Cannot open the OAK.");
    const auto model = device->getConnectedIMU();
    std::cout << "Connected IMU: " << model << std::endl;
    if (model.empty() || model == "NONE") throw std::runtime_error("No IMU reported.");

    // Keep resolution fixed across filter trials.
    auto stereo = pipeline.create<dai::node::StereoDepth>()->build(true);
    stereo->initialConfig->setDepthUnit(dai::DepthUnit::MILLIMETER);
    stereo->setLeftRightCheck(true);
    configureSubpixel(*stereo->initialConfig, options.subpixel);
    const std::string precision = options.subpixel == SubpixelMode::ThreeBits ? "3" : "off";
    std::cout << "OAK subpixel: " << precision << std::endl;
    configureDepthFilters(*stereo->initialConfig, options.filters);
    const std::string filter = options.filters == FilterMode::Speckle ? "speckle" : "off";
    std::cout << "Depth filters: " << filter << std::endl;
    configureDecimation(*stereo->initialConfig, 1);
    auto depthQueue = stereo->depth.createOutputQueue(16, false);

    auto imu = pipeline.create<dai::node::IMU>();
    imu->enableIMUSensor(dai::IMUSensor::GYROSCOPE_RAW, 100);
    imu->setBatchReportThreshold(1);
    imu->setMaxBatchReports(10);
    auto imuQueue = imu->out.createOutputQueue(100, false);

    std::filesystem::create_directories("recordings");
    const auto id = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
    // Keep the timestamp first so paired logs sort chronologically.
    const std::string label = options.axisTrial() ? "_" + options.experiment.substr(2)
                                                  : (forward ? "_forward" : "");
    const std::string trial = stationary ? "_stationary_" + filter
        : (options.filters == FilterMode::Speckle ? "_speckle" : "");
    const auto suffix = std::to_string(id) + label + trial + "_sp" + precision + ".csv";
    const auto path = "recordings/sync_" + suffix;
    // Buffer timestamp rows so failed attempts never enter the replay file.
    std::ostringstream log;
    log << std::fixed << std::setprecision(9);
    std::vector<atlas::SensorStamp> depth, gyro;
    pipeline.start();
    std::cout << (options.axisTrial() ? "20-second axis test. Start upright. Turn once on cue and hold the final pose." :
                  forward ? "20-second forward test. Keep the scene fixed. Wait for MOVE CAMERA." :
                  stationary ? "20-second stationary test. Leave the camera untouched." :
                  timed ? "20-second turn test. Hold still until the TURN RIGHT prompt."
                       : "Capturing depth timestamps and gyro rates for 12 seconds...") << std::endl;
    // Match replay calibration to the first gyro sample. Host time limits a stalled capture.
    atlas::CalibrationAttempts calibration;
    constexpr int maxAttempts = atlas::CalibrationAttempts::limit;
    if (timed) std::cout << "Support the camera. Checking 5 seconds of stillness (1/"
                         << maxAttempts << ")." << std::endl;
    const auto deadline = steady_clock::now() + seconds(timed ? 30 + 5 * (maxAttempts - 1) : 12);
    int nextCue = 0;
    double elapsed = 0;
    while (steady_clock::now() < deadline && (!timed || elapsed < 20)) {
        // Drain each queue independently. USB delivery order is not measurement order.
        for (const auto& frame : depthQueue->tryGetAll<dai::ImgFrame>()) {
            const double t = duration<double>(frame->getTimestampDevice().time_since_epoch()).count();
            depth.push_back({frame->getSequenceNum(), t});
#ifdef ATLAS_WITH_OPEN3D
            // Keep roughly 10 Hz in RAM from four seconds onward. No images written to disk.
            if (compare && elapsed >= 4 && depth.size() % 3 == 0 && scans.size() < 200)
                scans.push_back({t, convertOakFrame(*frame)});
#endif
            log << "depth," << frame->getSequenceNum() << ',' << t << ",,,\n";
        }
        for (const auto& batch : imuQueue->tryGetAll<dai::IMUData>()) {
            for (const auto& packet : batch->packets) {
                const auto& g = packet.gyroscope;
                const double t = duration<double>(g.getTimestampDevice().time_since_epoch()).count();
                gyro.push_back({g.sequence, t});
                if (timed) rates.push_back({g.x, g.y, g.z});
                elapsed = t - gyro.front().seconds;
                if (timed && !calibration.passed && t >= gyro.front().seconds + 5.) {
                    const auto check = atlas::checkCalibration(gyro, rates);
                    std::cout << check << std::endl;
                    calibration.finish(check);
                    if (!calibration.passed) {
                        std::cout << "HOLD STILL. Retrying calibration (" << calibration.attempt
                                  << "/" << maxAttempts << ")." << std::endl;
                        gyro.clear();
                        rates.clear();
                        depth.clear();
#ifdef ATLAS_WITH_OPEN3D
                        scans.clear();
#endif
                        log.str("");
                        elapsed = 0;
                        nextCue = 0;
                        continue;
                    }
                }
                if (timed && elapsed >= nextCue && elapsed < 20) {
                    const char* cue = options.cue(elapsed);
                    std::cout << int(elapsed) << " s  " << cue << std::endl;
                    nextCue = int(elapsed) + 1;
                }
                log << "gyro," << g.sequence << ',' << t << ',' << g.x << ',' << g.y << ',' << g.z << '\n';
            }
        }
        std::this_thread::sleep_for(milliseconds(2));
    }
    if (timed && !calibration.passed) throw std::runtime_error("Gyro calibration timed out.");
    std::ofstream outputLog;
    outputLog.exceptions(std::ios::failbit | std::ios::badbit);
    outputLog.open(path);
    outputLog << "sensor,sequence,device_seconds,x_rad_s,y_rad_s,z_rad_s\n" << log.str();
    outputLog.close();
    std::cout << "Saved " << depth.size() << " depth timestamps and " << gyro.size()
              << " gyro samples to " << path << std::endl;
    if (timed && elapsed < 20) throw std::runtime_error("Gyro stopped before 20 seconds.");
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
#ifdef ATLAS_WITH_OPEN3D
    if (compare) {
        pipeline.stop();
        std::cout << "Capture complete. Comparing ICP on " << scans.size() << " scans..." << std::endl;
        const bool reuse = options.compareCoverage && atlas::sameCoverageDecisions(scans, .40, .30);
        if (options.compareCoverage)
            std::cout << (reuse ? "Same coverage decisions. One pass will supply both files."
                                : "Coverage decisions differ. Running two independent passes.") << std::endl;
        auto saveComparison = [&](int percentValid, const std::string& reusePath = "") {
            std::string result = "recordings/compare_" + suffix;
            if (options.compareCoverage)
                result.insert(result.size() - 4, "_coverage" + std::to_string(percentValid));
            if (!reusePath.empty()) {
                std::filesystem::copy_file(reusePath, result);
                std::cout << "30% reuses the 40% results. ";
            } else {
                std::ofstream output;
                output.exceptions(std::ios::failbit | std::ios::badbit);
                output.open(result);
                output << std::setprecision(12);
                atlas::compareTurn(scans, gyro, rates, output, percentValid / 100.0, &std::cout);
                output.close();
            }
            std::cout << "Comparison saved to " << result << std::endl;
            return result;
        };
        const auto first = saveComparison(40);
        if (options.compareCoverage) saveComparison(30, reuse ? first : "");
    }
#endif
} catch (const std::exception& e) {
    std::cerr << "Timing check failed: " << e.what() << '\n';
    return 1;
}
