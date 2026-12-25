#include "oak_camera.hpp"
#include "recording.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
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

constexpr int radius = 15;
constexpr int area = (2 * radius + 1) * (2 * radius + 1);

cv::Rect centerBox(const DepthFrame& frame) {
    if (frame.width <= 2 * radius || frame.height <= 2 * radius)
        throw std::runtime_error("Expected a frame at least 31 x 31.");
    return {frame.width / 2 - radius, frame.height / 2 - radius, 2 * radius + 1, 2 * radius + 1};
}

std::vector<double> centerDepths(const DepthFrame& frame) {
    const auto box = centerBox(frame);
    std::vector<double> patch;
    for (int y = box.y; y < box.y + box.height; ++y) {
        for (int x = box.x; x < box.x + box.width; ++x) {
            const double z = frame.meters.at(y * frame.width + x);
            if (z > 0 && std::isfinite(z)) patch.push_back(z);
        }
    }
    return patch;
}

cv::Mat previewPanel(const DepthFrame& frame, const std::string& position, const std::string& mode,
                     const std::vector<double>& patch, bool ready) {
    cv::Mat levels(frame.height, frame.width, CV_8U);
    for (std::size_t i = 0; i < levels.total(); ++i) {
        const double z = frame.meters.at(i);
        levels.data[i] = z > 0 && std::isfinite(z)
            ? 1 + cvRound(220 * (3.0 - std::clamp(z, .4, 3.0)) / 2.6) : 0;
    }
    cv::Mat color;
    cv::applyColorMap(levels, color, cv::COLORMAP_TURBO);
    color.setTo(cv::Scalar::all(0), levels == 0);
    const auto box = centerBox(frame);
    cv::rectangle(color, box, cv::Scalar::all(0), 5);
    cv::rectangle(color, box, cv::Scalar::all(255), 2);
    cv::Mat panel;
    cv::copyMakeBorder(color, panel, 36, 36, 0, 0, cv::BORDER_CONSTANT, cv::Scalar(40,25,15));
    const auto reading = ready ? std::to_string(std::lround(100 * median(patch))) + " cm"
                               : "low coverage";
    cv::putText(panel, position + "  /  subpixel " + mode + "     Center: " + reading +
                "     Valid: " + std::to_string(patch.size() * 100 / area) + "%",
                {12,24}, cv::FONT_HERSHEY_SIMPLEX, .54, {210,240,200}, 1, cv::LINE_AA);
    const auto hint = position == "DEMO" ? "Preview test only    Closes automatically" :
                      "Fill white box with target    SPACE capture    ESC cancel";
    cv::putText(panel, hint,
                {12,panel.rows-12}, cv::FONT_HERSHEY_SIMPLEX, .55, {255,255,255}, 1, cv::LINE_AA);
    return panel;
}

constexpr auto title = "ATLAS depth check";

void previewTest() {
    // No device or measurement log needed to verify the installed GUI backend.
    DepthFrame demo{0, 640, 400, {450, 450, 320, 200}, std::vector<double>(640 * 400, 2.8)};
    for (int y = 70; y < 330; ++y)
        for (int x = 230; x < 410; ++x) demo.meters[y * 640 + x] = 1.;
    const auto panel = previewPanel(demo, "DEMO", "off", centerDepths(demo), true);
    const auto box = centerBox(demo);
    if (panel.at<cv::Vec3b>(36 + box.y, box.x) != cv::Vec3b(255, 255, 255))
        throw std::runtime_error("Preview outline missing.");
    cv::imshow(title, panel);
    cv::waitKey(250);
    if (cv::getWindowProperty(title, cv::WND_PROP_VISIBLE) < 1)
        throw std::runtime_error("Preview window is not visible.");
    cv::waitKey(2750);
    cv::destroyAllWindows();
}

void aim(Camera& camera, const std::string& position, const std::string& mode) {
    std::cout << "Waiting for Space in the ATLAS depth check window." << std::endl;
    while (auto frame = camera.capture()) {
        const auto patch = centerDepths(*frame);
        const bool ready = patch.size() > area / 2;
        const auto panel = previewPanel(*frame, position, mode, patch, ready);
        cv::imshow(title, panel);
        const int key = cv::waitKey(10);
        if (key == 27 || cv::getWindowProperty(title, cv::WND_PROP_VISIBLE) < 1)
            throw std::runtime_error("Capture cancelled.");
        if (key == ' ' && ready) {
            cv::destroyWindow(title);
            std::cout << "Capturing 30 frames. Keep target still." << std::endl;
            return;
        }
    }
    throw std::runtime_error("No live depth frame.");
}

double measure(Camera& camera, const std::string& position, const std::string& mode,
               std::ostream& log, bool preview) {
    camera.start();
    if (preview) aim(camera, position, mode);
    std::vector<double> depths;
    for (int i = 0; i < 30; ++i) {
        const auto frame = camera.capture();
        if (!frame) throw std::runtime_error("Expected 30 frames.");
        const auto patch = centerDepths(*frame);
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
    if (argc == 2 && std::string(argv[1]) == "--demo") {
        previewTest();
        return 0;
    }
    const bool replay = argc == 6 && std::string(argv[1]) == "--replay";
    const bool preview = argc == 1 || (argc == 2 && std::string(argv[1]) == "--preview");
    const bool terminal = argc == 2 && std::string(argv[1]) == "--no-preview";
    if (!terminal && !replay && !preview)
        throw std::invalid_argument("Usage: atlas_depth_check [--preview | --demo | --no-preview | --replay near_off near_3 far_off far_3]");
    if (!replay)
        std::cout << (preview ? "LIVE PREVIEW ON - four Space confirmations required."
                              : "TERMINAL ONLY - no preview window.") << std::endl;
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
        if (preview) {
            std::cout << "Place target at " << position << " edge. Press Space in each of the two previews." << std::endl;
        } else if (!replay) {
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
            depth[i][j] = measure(*camera, position, j ? "3" : "off", log, preview);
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
