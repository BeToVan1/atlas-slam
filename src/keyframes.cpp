#include "keyframe_scan.hpp"
#include "rotation3d.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>

namespace {
bool preview(const cv::Mat& image, const atlas::Estimate& result, double coverage, int count,
             std::optional<int> chairDegrees) {
    using atlas::TrackingState;
    const char* title = "ATLAS  /  RGB-D keyframes";
    cv::Mat panel;
    cv::copyMakeBorder(image, panel, 42, 42, 0, 0, cv::BORDER_CONSTANT, {35, 23, 12});
    auto text = [&](int x, int y, const std::string& value, cv::Scalar color) {
        cv::putText(panel, value, {x,y}, cv::FONT_HERSHEY_SIMPLEX, .55, color, 1, cv::LINE_AA);
    };
    const cv::Scalar mint(207, 232, 107), white(245, 237, 225), amber(89, 183, 255);
    text(14, 27, chairDegrees ? "Chair   " + std::to_string(*chairDegrees) + " deg" : "ATLAS   /   RGB-D", mint);
    text(216, 27, std::to_string(count) + " saved", white);
    text(434, 27, std::to_string(int(100 * coverage)) + "% usable depth", white);
    if (chairDegrees) {
        if (!count)
            text(14, panel.rows-15, "Start facing nearby textured furniture", amber);
        else if (*chairDegrees >= 370)
            text(14, panel.rows-15, "Full turn  /  Press Esc to finish", mint);
        else if (coverage < atlas::chairCoverage)
            text(14, panel.rows-15, "Low depth  /  Skipping view, keep turning slowly", amber);
        else
            text(14, panel.rows-15, "Turn slowly in one direction to 370 deg", mint);
    } else if (coverage < atlas::minimumKeyframeCoverage)
        text(14, panel.rows-15, "Low depth  /  Aim at nearby textured furniture", amber);
    else if (result.state == TrackingState::Waiting)
        text(14, panel.rows-15, "Waiting  /  Include a corner or more objects", amber);
    else if (result.state == TrackingState::Assisted || !result.accepted())
        text(14, panel.rows-15, "Paused  /  Return to the last view", amber);
    else if (count == 1)
        text(14, panel.rows-15, "First view saved  /  Start rotating slowly now", mint);
    else
        text(14, panel.rows-15, "Tracking  /  Move slowly     15 cm or 10 deg", mint);
    text(512, panel.rows-15, "Esc  Finish", white);
    cv::imshow(title, panel);
    const int key = cv::waitKey(1);
    return key != 27 && key != 'q' && cv::getWindowProperty(title, cv::WND_PROP_VISIBLE) >= 1;
}
}

int main(int argc, char** argv) try {
    const bool chair = argc == 3 && std::string_view(argv[2]) == "--left-chair";
    if ((argc != 2 && !chair) || std::string_view(argv[1]).substr(0, 2) == "--")
        throw std::invalid_argument("Usage: atlas_keyframes NEW_DIRECTORY [--left-chair]");
    const std::filesystem::path folder(argv[1]);
    if (std::filesystem::exists(folder)) throw std::runtime_error("Choose a new recording directory.");
    std::cout << "Hold still for calibration. Wait for the signal to rotate." << std::endl;
    auto camera = openRgbdCamera(true);
    atlas::KeyframeScan scan(folder, chair ? atlas::ScanMode::LeftChair : atlas::ScanMode::Freehand);
    atlas::ChairSweep sweep;
    bool interrupted = false;
    atlas::LiveRotation rotation;
    atlas::Tracker3D tracker(.04, atlas::YawMode::InitialGuess, atlas::ReferenceMode::Keyframe,
                             atlas::minimumKeyframeCoverage);
    while (!scan.full()) {
        auto pair = camera->capture();
        const double coverage = atlas::limitRoomDepth(pair.depth);
        const auto turn = rotation.next(pair.depth.gyro.get());
        const auto result = chair ? sweep.update(pair.depth, turn, coverage)
                                  : tracker.updateWithRotation(pair.depth, turn);
        const int before = scan.count();
        scan.consider(pair, result, coverage);
        if (before == 0 && scan.count() == 1)
            std::cout << "First view saved. Start rotating slowly now. Press Esc to finish." << std::endl;
        if (result.state == atlas::TrackingState::RestartRequired) {
            std::cerr << "Tracking lost (" << result.rejection << "). Start a new scan.\n";
            interrupted = true;
            break;
        }
        if (!preview(pair.bgr, result, coverage, scan.count(),
                     chair ? std::optional<int>(sweep.degrees()) : std::nullopt)) break;
    }
    if (scan.full()) std::cout << "Reached the 600-view limit.\n";
    std::cout << "Saved " << scan.count() << " RGB-D keyframes in " << folder << '\n';
    return scan.count() && !interrupted ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
