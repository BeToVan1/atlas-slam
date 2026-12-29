#include "room_preview.hpp"
#include "pivot_tracker.hpp"
#include "room_scan.hpp"
#include <limits>

int main() {
    using atlas::TrackingState;
    DepthFrame frame{1, 4, 1, {2, 2, 1.5, 0}, {0, .25, 4, 4.01}};
    const auto panel = atlas::roomPanel(frame, TrackingState::Tracking, 10);
    const cv::Vec3b black(0, 0, 0);
    auto pixel = [&](int column) { return panel.at<cv::Vec3b>(300, column); };
    if (pixel(100) != black || pixel(700) != black) return 1;
    if (pixel(300) == black || pixel(500) == black || pixel(300) == pixel(500)) return 2;
    const auto lost = atlas::roomPanel(frame, TrackingState::Lost, 10);
    if (cv::norm(lost, panel, cv::NORM_INF) == 0) return 3;
    const auto pivot = atlas::roomPanel(frame, TrackingState::Tracking, 10, true);
    if (cv::norm(pivot, panel, cv::NORM_INF) == 0) return 6;
    frame.meters[1] = std::numeric_limits<double>::quiet_NaN();
    if (atlas::roomPanel(frame, TrackingState::Waiting, 0).at<cv::Vec3b>(300, 300) != black)
        return 4;
    frame.meters.pop_back();
    try {
        atlas::roomPanel(frame, TrackingState::Tracking, 10);
        return 5;
    } catch (const std::invalid_argument&) {}

    // A single flat surface is enough for a pivot, even after a long depth dropout.
    atlas::PivotTracker tracker;
    DepthFrame wall{1, 20, 10, {10, 10, 10, 5}, std::vector<double>(200, 2.)};
    DepthFrame blank = wall;
    blank.meters.assign(200, 5.);
    if (tracker.update(blank, std::nullopt).accepted()) return 7;
    const auto first = tracker.update(wall, std::nullopt);
    if (!first.accepted() || !first.pose.matrix().isIdentity()) return 8;
    const Eigen::Quaterniond yaw(Eigen::AngleAxisd(std::acos(-1.) / 12, Eigen::Vector3d::UnitY()));
    for (int i = 0; i < 6; ++i)
        if (tracker.update(blank, yaw).state != TrackingState::Waiting) return 9;
    const Eigen::Quaterniond pitch(Eigen::AngleAxisd(-std::acos(-1.) / 6, Eigen::Vector3d::UnitX()));
    const auto next = tracker.update(wall, pitch);
    const auto expected = atlas::cameraPose(Eigen::Vector3d::Zero(), 90, 30, 0);
    if (!next.accepted() || !next.pose.matrix().isApprox(expected.matrix(), 1e-9)) return 10;
    // A gyro gap is different. Even later valid turns cannot bridge it.
    if (tracker.update(wall, std::nullopt).state != TrackingState::RestartRequired ||
        tracker.update(wall, yaw).accepted()) return 11;

    // Simulate a pause, a slow revolution in each direction and a return
    // across the +/-180 degree boundary. Count real writes to the .room file.
    for (int sign : {-1, 1}) {
        const auto path = std::filesystem::path("test-pivot-spacing.room");
        {
            atlas::RoomScan scan(path);
            auto save = [&](double degrees) {
                ++wall.sequence;
                return scan.samplePivot(wall, atlas::cameraPose(
                    Eigen::Vector3d::Zero(), sign * degrees, 0, 0));
            };
            for (int i = 0; i < 1200; ++i) if (!save(0)) return 12;
            if (scan.savedViews() != 3 || !save(.6) || scan.savedViews() != 3) return 13;
            for (int i = 1; i <= 450; ++i) {
                if (!save(i * .8) || !save(i * .8) || scan.savedViews() != 3 + i) return 14;
            }
        }
        const auto bytes = std::filesystem::file_size(path);
        std::filesystem::remove(path);
        if (bytes != 44 + 453 * (104 + 2 * wall.meters.size())) return 15;
    }
}
