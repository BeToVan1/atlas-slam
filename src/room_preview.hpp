#pragma once
#include "tracker3d.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>

namespace atlas {
// Preview the input depth without building or transmitting a second, live map.
inline cv::Mat roomPanel(const DepthFrame& frame, TrackingState state, int saved, bool pivot = false) {
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.meters.size() != std::size_t(frame.width) * frame.height)
        throw std::invalid_argument("Invalid preview frame dimensions");
    cv::Mat levels(frame.height, frame.width, CV_8U);
    for (std::size_t i = 0; i < levels.total(); ++i) {
        const double z = frame.meters[i];
        levels.data[i] = z >= .25 && z <= 4. ? 1 + cvRound((4. - z) * 60.) : 0;
    }
    cv::Mat colors;
    cv::applyColorMap(levels, colors, cv::COLORMAP_TURBO);
    colors.setTo(cv::Scalar::all(0), levels == 0);
    cv::Mat panel(600, 800, CV_8UC3, cv::Scalar(35, 23, 12));
    cv::resize(colors, panel(cv::Rect(0, 54, 800, 500)), {800, 500}, 0, 0, cv::INTER_NEAREST);
    const cv::Scalar mint(207, 232, 107), white(245, 237, 225), amber(89, 183, 255);
    auto text = [&](int x, int y, const std::string& value, cv::Scalar color) {
        cv::putText(panel, value, {x,y}, cv::FONT_HERSHEY_SIMPLEX, .57, color, 1, cv::LINE_AA);
    };
    text(16, 33, pivot ? "ATLAS   /   PIVOT" : "ATLAS   /   ROOM", mint);
    text(581, 33, std::to_string(saved) + " / 600 views saved", white);
    switch (state) {
        case TrackingState::Waiting:
            text(215, 33, pivot && saved ? "No depth  /  Turn slowly" : "Waiting for usable depth", amber); break;
        case TrackingState::Uncertain:
        case TrackingState::Lost: text(215, 33, "Paused  /  Return to last view", amber); break;
        case TrackingState::RestartRequired:
            text(215, 33, pivot ? "Gyro gap  /  Restart scan" : "Tracking lost  /  Restart scan", amber); break;
        default: text(215, 33, pivot ? "Gyro ready  /  0.7 deg spacing" : "Tracking  /  Move slowly", mint); break;
    }
    text(16, 583, "Depth   0.25 - 4 m      Black = no reading in range", white);
    text(600, 583, "Esc   Finish scan", mint);
    return panel;
}

inline bool showRoomPreview(const DepthFrame& frame, TrackingState state, int saved, bool pivot = false) {
    const char* title = "ATLAS  /  Room recorder";
    cv::imshow(title, roomPanel(frame, state, saved, pivot));
    const int key = cv::waitKey(1);
    return key != 27 && key != 'q' && cv::getWindowProperty(title, cv::WND_PROP_VISIBLE) >= 1;
}
}
