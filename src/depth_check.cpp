#include "oak_camera.hpp"
#include "recording.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    return (values[(n - 1) / 2] + values[n / 2]) / 2;
}

// Only measure a small central patch so the surrounding wall has less influence.
double measure(Camera& camera, const std::string& position, const std::string& mode,
               std::ostream& log) {
    camera.start();
    std::vector<double> depths;
    constexpr int radius = 15;
    constexpr int area = (2 * radius + 1) * (2 * radius + 1);
    for (int i = 0; i < 30; ++i) {
        const auto frame = camera.capture();
        if (!frame || frame->width <= 2 * radius || frame->height <= 2 * radius)
            throw std::runtime_error("Expected 30 frames at least 31 x 31.");
        std::vector<double> patch;
        for (int y = -radius; y <= radius; ++y) {
            for (int x = -radius; x <= radius; ++x) {
                const int index = (frame->height / 2 + y) * frame->width + frame->width / 2 + x;
                const double z = frame->meters.at(index);
                if (z > 0 && std::isfinite(z)) patch.push_back(z);
            }
        }
        log << position << ',' << mode << ',' << frame->sequence << ',' << patch.size() << ',';
        if (patch.size() > area / 2) {
            depths.push_back(median(patch));
            log << depths.back();
        }
        log << '\n';
    }
    camera.stop();
    log.flush();
    if (depths.size() < 24)
        throw std::runtime_error("Low center coverage. Aim at a well-lit, textured cover and retry.");
    const double depth = median(depths);
    std::cout << position << " / subpixel " << mode << " : " << depth * 100 << " cm ("
              << depths.size() << "/30 usable frames)" << std::endl;
    return depth;
}
}

int main(int argc, char** argv) try {
    const bool replay = argc == 6 && std::string(argv[1]) == "--replay";
    if (argc != 1 && !replay)
        throw std::invalid_argument("Usage: atlas_depth_check [--replay near_off near_3 far_off far_3]");
    std::filesystem::create_directories("recordings");
    using namespace std::chrono;
    const auto id = duration_cast<microseconds>(system_clock::now().time_since_epoch()).count();
    const auto path = std::string("recordings/") + (replay ? "replay_" : "depth_check_") +
                      std::to_string(id) + ".csv";
    std::ofstream log;
    log.exceptions(std::ios::failbit | std::ios::badbit);
    log.open(path);
    log << "position,subpixel,sequence,valid_of_961,median_m\n" << std::setprecision(12);
    std::cout << std::fixed << std::setprecision(2);
    double depth[2][2]{};
    for (int i = 0; i < 2; ++i) {
        const std::string position = i ? "far" : "near";
        if (!replay) {
            std::cout << "Place the upright target at the " << position
                      << " edge of the paper. Keep the camera fixed. Press Enter to capture both modes."
                      << std::endl;
            std::string line;
            if (!std::getline(std::cin, line)) throw std::runtime_error("Capture cancelled.");
        }
        for (int j = 0; j < 2; ++j) {
            std::unique_ptr<Camera> camera;
            if (replay) {
                camera = std::make_unique<PlaybackCamera>(argv[2 + i * 2 + j]);
            } else {
                // Reopening the OAK after changing modes takes time on USB.
                if (i || j) std::this_thread::sleep_for(seconds(2));
                OakOptions options;
                options.decimation = 1;
                options.filters = FilterMode::Off;
                options.subpixel = j ? SubpixelMode::ThreeBits : SubpixelMode::Off;
                camera = makeOakCamera(options);
            }
            depth[i][j] = measure(*camera, position, j ? "3" : "off", log);
        }
    }
    log.close();
    std::cout << "Far minus near (cm): off=" << 100 * (depth[1][0] - depth[0][0])
              << "  3-bit=" << 100 * (depth[1][1] - depth[0][1])
              << "\nSaved " << path << '\n';
} catch (const std::exception& error) {
    std::cerr << "Depth check failed: " << error.what() << '\n';
    return 1;
}
