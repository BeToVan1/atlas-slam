#include "room_preview.hpp"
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
    frame.meters[1] = std::numeric_limits<double>::quiet_NaN();
    if (atlas::roomPanel(frame, TrackingState::Waiting, 0).at<cv::Vec3b>(300, 300) != black)
        return 4;
    frame.meters.pop_back();
    try {
        atlas::roomPanel(frame, TrackingState::Tracking, 10);
        return 5;
    } catch (const std::invalid_argument&) {}
}
