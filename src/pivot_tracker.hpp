#pragma once
#include "tracker3d.hpp"
#include <algorithm>

namespace atlas {
// For rotation about the camera center only. A blank wall can hide depth,
// but the gyro still measures the turn through that part of the sweep.
class PivotTracker {
    Eigen::Quaterniond orientation = Eigen::Quaterniond::Identity();
    bool started = false;
    bool broken = false;
public:
    Estimate update(const DepthFrame& frame, const std::optional<Eigen::Quaterniond>& turn) {
        if (started) {
            if (!turn || !(std::abs(turn->squaredNorm() - 1.) < 1e-6)) broken = true;
            if (!broken) orientation = (orientation * *turn).normalized();
        }
        Pose3D pose = Pose3D::Identity();
        pose.linear() = orientation.toRotationMatrix();
        // No visual registration to recover an unknown rotation after a gap.
        if (broken) return {pose, 0, 0, TrackingState::RestartRequired, "gyro_gap"};

        const auto usable = std::count_if(frame.meters.begin(), frame.meters.end(),
            [](double z) { return z >= .25 && z <= 4.; });
        if (usable < 100) return {pose, 0, 0, TrackingState::Waiting, "depth_coverage"};
        started = true;
        return {pose, 0, 0, TrackingState::Tracking, {}, true};
    }
};
}
