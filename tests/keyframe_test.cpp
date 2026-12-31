#include "keyframe_scan.hpp"
#include <chrono>
#include <limits>

int main() {
    using namespace atlas;
    const auto origin = Pose3D::Identity();
    Estimate current{origin, 1, 0};
    if (!shouldSave(std::nullopt, current, .30) || shouldSave(std::nullopt, current, .299)) return 1;
    current.pose = cameraPose({.149, 0, 0}, 9.99, 0, 0);
    if (shouldSave(origin, current, 1)) return 2;
    current.pose = cameraPose({0, 0, 0}, 0, -10, 0);
    if (!shouldSave(origin, current, .30)) return 3;
    current.pose = cameraPose({0, 0, 0}, -179, 0, 0);
    if (shouldSave(cameraPose({0, 0, 0}, 179, 0, 0), current, 1)) return 4;
    current.pose = cameraPose({.30, 0, 0}, 20, 0, 0);
    for (auto state : {TrackingState::Lost, TrackingState::Assisted, TrackingState::Uncertain,
                       TrackingState::RestartRequired, TrackingState::Waiting}) {
        current.state = state;
        if (shouldSave(origin, current, 1) || shouldSave(std::nullopt, current, 1)) return 5;
    }
    current.state = TrackingState::Recovered;
    if (!shouldSave(origin, current, .30) || shouldSave(origin, current, .29)) return 6;

    RgbdFrame pair{{42, 3, 2, {2, 2, 1, 1},
                   {.25, .249, 4., 4.001, std::numeric_limits<double>::quiet_NaN(), 2.125}},
                   cv::Mat(2, 3, CV_8UC3, cv::Scalar(3, 17, 211)), 100000, 101000};
    const auto coverage = limitRoomDepth(pair.depth);
    if (coverage != .5 || pair.depth.meters != std::vector<double>{.25, 0, 4, 0, 0, 2.125}) return 7;
    const std::filesystem::path folder = "test-keyframes-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    {
        KeyframeScan scan(folder);
        scan.consider(pair, {origin, 1, 0}, coverage);
        for (double x : {.05, .10, .15, .20}) {
            ++pair.depth.sequence;
            pair.depthUs += 33000;
            pair.colorUs += 33000;
            pair.bgr.setTo(cv::Scalar(7, 11, pair.depth.sequence));
            scan.consider(pair, {cameraPose({x, 0, 0}, 0, 0, 0), 1, 0}, coverage);
        }
        if (scan.count() != 2) return 8;
    }
    try {
        KeyframeScan duplicate(folder);
        return 9;
    } catch (const std::runtime_error&) {}
    {
        std::ifstream index(folder / "frames.csv");
        std::string line;
        std::getline(index, line);
        if (!std::getline(index, line) || line != "0,42,100000,101000,color_0.png") return 10;
        if (!std::getline(index, line) || line != "1,45,199000,200000,color_1.png" ||
            std::getline(index, line)) return 11;
        const auto photo = cv::imread((folder / "color_1.png").string());
        if (photo.empty() || photo.at<cv::Vec3b>(0,0) != cv::Vec3b(7,11,45)) return 12;
        // ATR1 header and first record, then sequence and first transform row.
        std::ifstream depth(folder / "depth.room", std::ios::binary);
        depth.seekg(44 + 104 + 6 * 2);
        std::uint64_t sequence;
        double row[4];
        depth.read(reinterpret_cast<char*>(&sequence), sizeof(sequence));
        depth.read(reinterpret_cast<char*>(row), sizeof(row));
        if (!depth || sequence != 45 || row[3] != .15) return 13;
    }
    std::filesystem::remove_all(folder);
}
