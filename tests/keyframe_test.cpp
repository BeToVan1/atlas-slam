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
    {
        // A textured surface 2 m away, with a simulated 16 cm tracker drift.
        cv::Mat photo(240, 320, CV_8UC3);
        cv::RNG random(712);
        random.fill(photo, cv::RNG::UNIFORM, 0, 256);
        RgbdFrame view{{1, 320, 240, {300, 300, 160, 120},
                        std::vector<double>(photo.total(), 2.)}, photo, 0, 0};
        KeyframeScan scan(folder / "drift");
        scan.consider(view, {origin, 1, 0}, 1);
        const auto drift = cameraPose({.16, 0, 0}, 0, 0, 0);
        scan.consider(view, {drift, 1, 0}, 1);
        if (scan.count() != 1) return 14;

        // Moving right by 20 cm shifts the picture left by 30 pixels.
        cv::Mat shifted;
        cv::warpAffine(photo, shifted, cv::Matx23d(1, 0, -30, 0, 1, 0), photo.size());
        view.bgr = shifted;
        if (smallVisualMotion(view, photo)) return 15;
        scan.consider(view, {cameraPose({.36, 0, 0}, 0, 0, 0), 1, 0}, 1);
        if (scan.count() != 2) return 16;
        std::ifstream room(folder / "drift" / "depth.room", std::ios::binary);
        room.seekg(44 + 104 + photo.total() * 2 + 8 + 3 * sizeof(double));
        double x = 0;
        room.read(reinterpret_cast<char*>(&x), sizeof(x));
        if (!room || std::abs(x - .20) > .001) return 17;
        view.bgr = cv::Mat::zeros(photo.size(), photo.type());
        if (smallVisualMotion(view, photo)) return 18;
    }
    {
        ChairSweep sweep;
        KeyframeScan scan(folder / "chair", ScanMode::LeftChair);
        RgbdFrame view{{0, 40, 20, {30, 30, 20, 10}, std::vector<double>(800)},
                       cv::Mat::zeros(20, 40, CV_8UC3), 0, 0};
        const Eigen::Quaterniond step(Eigen::AngleAxisd(std::acos(-1.) / 180.,
                                                       Eigen::Vector3d::UnitY()));
        if (sweep.update(view.depth, step, 0).accepted()) return 19;
        for (int i = 0; i <= 370; ++i) {
            view.depth.sequence++;
            // 15% at the start, then no depth and finally a few weak views.
            const int pixels = i < 6 || i >= 20 ? 120 : (i < 16 ? 0 : 119);
            std::fill_n(view.depth.meters.begin(), pixels, 2.);
            std::fill(view.depth.meters.begin() + pixels, view.depth.meters.end(), 0.);
            const auto fraction = limitRoomDepth(view.depth);
            const auto result = sweep.update(view.depth, step, fraction);
            if (sweep.degrees() != i || result.state == TrackingState::RestartRequired) return 20;
            scan.consider(view, result, fraction);
            if (i < 20 && scan.count() != 1) return 21;
            if (i == 20 && scan.count() != 2) return 22;
            const Eigen::Vector3d position = result.pose.translation();
            if (i == 90 && !position.isApprox(Eigen::Vector3d(.30, 0, .30))) return 23;
            if (i == 180 && !position.isApprox(Eigen::Vector3d(.60, 0, 0))) return 24;
            if (i == 360 && position.norm() > 1e-10) return 25;
        }
        if (scan.count() != 37) return 26;
        sweep.update(view.depth, step.inverse(), .15);
        if (sweep.degrees() != 369) return 27;
        const auto broken = sweep.update(view.depth, std::nullopt, .15);
        if (broken.state != TrackingState::RestartRequired || broken.rejection != "gyro_gap") return 28;
    }
    std::filesystem::remove_all(folder);
}
