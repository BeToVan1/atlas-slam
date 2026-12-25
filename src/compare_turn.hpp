#pragma once
#include "frame_turn.hpp"
#include "tracker3d.hpp"
#include <ostream>

namespace atlas {
struct TimedScan {
    double seconds;
    DepthFrame frame;
};

// Capture first, then run all three trackers on exactly the same frames without dropping data.
inline void compareTurn(const std::vector<TimedScan>& scans, const std::vector<SensorStamp>& gyro,
                        const std::vector<Rates>& rates, std::ostream& out) {
    if (scans.size() < 2) throw std::runtime_error("Too few scans to compare.");
    const double bias = stationaryBiasY(gyro, rates);
    Tracker3D baseline(.04), guided(.04), fixed(.04, YawMode::Fixed);
    std::size_t right = 0;
    out << "frame,seconds,gyro_step_rad,plain_ok,plain_yaw_rad,plain_distance_m,"
           "guided_ok,guided_yaw_rad,guided_distance_m,"
           "fixed_ok,fixed_yaw_rad,fixed_distance_m\n";
    auto writeEstimate = [&](const Estimate& e) {
        const auto forward = e.pose.linear().col(2);
        out << ',' << e.accepted() << ',' << std::atan2(forward.x(), forward.z())
            << ',' << e.pose.translation().norm();
    };
    for (std::size_t i = 0; i < scans.size(); ++i) {
        const auto& scan = scans[i];
        std::optional<double> yaw;
        if (i) {
            const double start = scans[i - 1].seconds;
            const auto raw = levelTurnRadians(gyro, rates, start, scan.seconds, right);
            if (raw) yaw = *raw + bias * (scan.seconds - start);
        }
        out << scan.frame.sequence << ',' << scan.seconds - gyro.front().seconds << ',';
        if (yaw) out << *yaw;
        writeEstimate(baseline.update(scan.frame));
        writeEstimate(guided.update(scan.frame, yaw));
        writeEstimate(fixed.update(scan.frame, yaw));
        out << '\n';
    }
}
}
