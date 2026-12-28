#include "oak_camera.hpp"
#include "recording.hpp"
#include "simulated_camera.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

// Fixed limits keep the same surface the same color between frames.
constexpr double nearM = 0.4, farM = 6.0;
constexpr int width = 800;
const cv::Scalar white(242, 238, 223), mint(213, 227, 94);

struct Reading {
    double validPercent;
    double center;
};

Reading measure(const DepthFrame& frame) {
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.meters.size() != std::size_t(frame.width) * frame.height)
        throw std::invalid_argument("Bad depth frame dimensions");
    const auto valid = [](double z) { return z > 0 && std::isfinite(z); };
    const auto count = std::count_if(frame.meters.begin(), frame.meters.end(), valid);
    std::vector<double> patch;
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) {
            int x = frame.width/2 + dx, y = frame.height/2 + dy;
            if (x < 0 || y < 0 || x >= frame.width || y >= frame.height) continue;
            double z = frame.meters[std::size_t(y) * frame.width + x];
            if (valid(z)) patch.push_back(z);
        }
    std::sort(patch.begin(), patch.end());
    const auto n = patch.size();
    const double center = n ? (patch[(n-1)/2] + patch[n/2]) / 2 : 0;
    return {100.0 * count / frame.meters.size(), center};
}

std::string number(double value, int precision) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << value;
    return out.str();
}

cv::Mat render(const DepthFrame& frame, const Reading& reading, const std::string& source,
               int turns, const std::string& hint) {
    cv::Mat levels(frame.height, frame.width, CV_8U);
    for (std::size_t i = 0; i < frame.meters.size(); ++i) {
        double z = frame.meters[i];
        levels.data[i] = z > 0 && std::isfinite(z)
            ? 1 + cvRound(220 * (farM - std::clamp(z, nearM, farM)) / (farM - nearM)) : 0;
    }
    cv::Mat colors;
    cv::applyColorMap(levels, colors, cv::COLORMAP_TURBO);
    colors.setTo(cv::Scalar::all(0), levels == 0);
    // Rotate the display and crosshair only. Record in the calibrated sensor grid.
    cv::Point center(frame.width/2, frame.height/2);
    for (int i = 0; i < turns; ++i) {
        center = cv::Point(colors.rows - 1 - center.y, center.x);
        cv::rotate(colors, colors, cv::ROTATE_90_CLOCKWISE);
    }
    const double scale = std::min(800.0/colors.cols, 600.0/colors.rows);
    const int w = std::max(1, cvRound(colors.cols * scale));
    const int h = std::max(1, cvRound(colors.rows * scale));
    cv::Mat panel(h+106+(hint.empty() ? 0 : 28), width, CV_8UC3, cv::Scalar(38, 25, 14));
    auto view = panel(cv::Rect((width-w)/2, 48, w, h));
    cv::resize(colors, view, view.size(), 0, 0, cv::INTER_NEAREST);
    cv::Point mid(cvRound((center.x + .5)*w/colors.cols - .5),
                  cvRound((center.y + .5)*h/colors.rows - .5));
    cv::circle(view, mid, 10, cv::Scalar::all(0), 3, cv::LINE_AA);
    cv::circle(view, mid, 10, white, 1, cv::LINE_AA);
    auto label = [&](int x, int y, std::string text, cv::Scalar color) {
        cv::putText(panel, text, {x,y}, cv::FONT_HERSHEY_SIMPLEX, .52, color, 1, cv::LINE_AA);
    };
    label(14,30,"ATLAS   /   "+source+"   #"+std::to_string(frame.sequence),mint);
    label(345,30,number(reading.validPercent,1)+"% valid",white);
    label(530,30,"Center 5x5   "+(reading.center ? number(reading.center,3)+" m" : "no depth"),mint);
    label(14,h+71,"Near 0.4 m",white);
    cv::Mat ramp(1,221,CV_8U);
    for (int x = 0; x < 221; ++x) ramp.data[x] = 221-x;
    cv::Mat legend;
    cv::applyColorMap(ramp, legend, cv::COLORMAP_TURBO);
    cv::resize(legend, panel(cv::Rect(120,h+59,300,12)), {300,12});
    label(435,h+71,"Far 6 m",white);
    label(538,h+71,"Black = missing depth",white);
    const auto& k = frame.intrinsics;
    label(14,h+96,std::to_string(frame.width)+" x "+std::to_string(frame.height)+
          "     fx "+number(k.fx,2)+"     fy "+number(k.fy,2)+
          "     cx "+number(k.cx,2)+"     cy "+number(k.cy,2),white);
    if (!hint.empty()) label(14,h+122,hint,mint);
    return panel;
}

int main(int argc, char** argv) try {
    const bool snapshot = argc == 4 && std::string(argv[2]) == "--snapshot";
    const bool record = argc == 4 && std::string(argv[2]) == "--record" && std::string(argv[1]) == "--oak";
    if (argc != 2 && !snapshot && !record)
        throw std::invalid_argument("Usage: atlas_depth (--oak | --sim | file.atlas) [--snapshot file.png] or atlas_depth --oak --record file.atlas");
    const std::string input = argv[1];
    if (record && (std::filesystem::path(argv[3]).extension() != ".atlas" || std::filesystem::exists(argv[3])))
        throw std::invalid_argument("Choose a new .atlas filename");
    if (snapshot && (std::filesystem::path(argv[3]).extension() != ".png" || std::filesystem::exists(argv[3])))
        throw std::invalid_argument("Choose a new .png filename");
    std::unique_ptr<Camera> camera;
    std::string label;
    if (input == "--oak") {
        OakOptions options;
        if (record) {
            // Match the full-resolution, unfiltered ladder clips.
            options.subpixel = SubpixelMode::ThreeBits;
            options.decimation = 1;
            options.filters = FilterMode::Off;
        }
        camera = makeOakCamera(options);
        label = "OAK";
    }
    else if (input == "--sim") { camera = std::make_unique<SimulatedCamera>(); label = "Simulator"; }
    else { camera = std::make_unique<PlaybackCamera>(input); label = "Playback"; }
    camera->start();
    const char* title = "ATLAS depth  |  Esc to close";
    int count = 0, turns = 0;
    const std::string hint = snapshot ? "" : record
        ? "R rotate preview    SPACE record 30 frames    ESC cancel"
        : "R rotate preview    ESC close";
    while (auto frame = camera->capture()) {
        const auto reading = measure(*frame);
        const auto image = render(*frame, reading, label, turns, hint);
        ++count;
        if (snapshot) {
            if (!cv::imwrite(argv[3], image)) throw std::runtime_error("Cannot save PNG");
            std::cout << label << " " << frame->width << "x" << frame->height
                      << " valid=" << reading.validPercent << "% center_m=" << reading.center << '\n';
            break;
        }
        cv::imshow(title, image);
        const int key = cv::waitKey(input == "--oak" ? 1 : 100);
        if (key == 27 || key == 'q' || cv::getWindowProperty(title, cv::WND_PROP_VISIBLE) < 1) break;
        if (key == 'r' || key == 'R') turns = (turns + 1) % 4;
        if (record && key == ' ') {
            cv::imshow(title, render(*frame, reading, label, turns, "Recording 30 frames... Hold still"));
            cv::waitKey(1);
            const auto saved = recordFrames(*camera, argv[3], 30);
            if (saved != 30) throw std::runtime_error("Camera stopped before 30 frames");
            std::cout << "Recorded " << saved << " frames to " << argv[3] << '\n';
            break;
        }
    }
    camera->stop();
    if (!count) throw std::runtime_error("No frames received");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
