#pragma once
#include "rotation3d.hpp"
#include "tracker3d.hpp"
#include "stillness.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <ostream>

namespace atlas {
struct TimedScan {
    double seconds;
    DepthFrame frame;
};

// Signed positions and steps use the axes of the first accepted camera pose.
inline void writeMotion(std::ostream& out, const Estimate& estimate,
                        std::optional<Eigen::Vector3d>& previous) {
    if (!estimate.accepted()) {
        previous.reset();
        out << ",,,,,,";
        return;
    }
    const Eigen::Vector3d position = estimate.pose.translation();
    out << ',' << position.x() << ',' << position.y() << ',' << position.z();
    if (previous) {
        const Eigen::Vector3d delta = position - *previous;
        out << ',' << delta.x() << ',' << delta.y() << ',' << delta.z();
    } else {
        out << ",,,";  // First frame or recovery. No consecutive pair to measure.
    }
    previous = position;
}

// Capture first, then run all five trackers on exactly the same frames without dropping data.
inline void compareTurn(const std::vector<TimedScan>& scans, const std::vector<SensorStamp>& gyro,
                        const std::vector<Rates>& rates, std::ostream& out, double minimumCoverage = .40) {
    if (scans.size() < 2) throw std::runtime_error("Too few scans to compare.");
    const auto bias = gyroBias(gyro, rates);
    std::size_t right = 0;
    const auto previousFrame = ReferenceMode::PreviousFrame;
    Tracker3D baseline(.04, YawMode::InitialGuess, previousFrame, minimumCoverage);
    Tracker3D guided(.04, YawMode::InitialGuess, previousFrame, minimumCoverage);
    Tracker3D fixed(.04, YawMode::Fixed, previousFrame, minimumCoverage);
    Tracker3D keyframe(.04, YawMode::Fixed, ReferenceMode::Keyframe, minimumCoverage);
    Tracker3D full(.04, YawMode::InitialGuess, ReferenceMode::Keyframe, minimumCoverage);
    std::optional<Eigen::Vector3d> fullPrevious;
    out << "frame,seconds,gyro_step_rad,plain_ok,plain_yaw_rad,plain_distance_m,"
           "guided_ok,guided_yaw_rad,guided_distance_m,"
           "fixed_ok,fixed_yaw_rad,fixed_distance_m";
    for (const auto* tracker : {"plain", "guided", "fixed"})
        for (const auto* field : {"x", "y", "z", "dx", "dy", "dz"})
            out << ',' << tracker << '_' << field << "_m";
    out << ",plain_likely_still,guided_likely_still,fixed_likely_still,"
           "keyframe_ok,keyframe_yaw_rad,keyframe_distance_m,keyframe_x_m,keyframe_y_m,keyframe_z_m,"
           "keyframe_dx_m,keyframe_dy_m,keyframe_dz_m,keyframe_likely_still,keyframe_overlap,keyframe_next_ref,"
           "depth_valid_fraction,plain_rejection,guided_rejection,fixed_rejection,keyframe_rejection,"
           "gyro3d_ok,gyro3d_yaw_rad,gyro3d_distance_m,gyro3d_x_m,gyro3d_y_m,gyro3d_z_m,"
           "gyro3d_dx_m,gyro3d_dy_m,gyro3d_dz_m,gyro3d_locked,gyro3d_qw,gyro3d_qx,gyro3d_qy,gyro3d_qz,"
           "gyro3d_overlap,gyro3d_next_ref,gyro3d_rejection\n";
    StillnessWindow keyWindow;
    std::optional<Eigen::Vector3d> keyPrevious;
    std::array<StillnessWindow, 3> windows;
    std::array<std::optional<Eigen::Vector3d>, 3> previous{};
    auto writeEstimate = [&](const Estimate& e) {
        const auto forward = e.pose.linear().col(2);
        out << ',' << e.accepted() << ',' << std::atan2(forward.x(), forward.z())
            << ',' << e.pose.translation().norm();
    };
    for (std::size_t i = 0; i < scans.size(); ++i) {
        const auto& scan = scans[i];
        std::optional<double> yaw;
        std::optional<Eigen::Quaterniond> rotation;
        if (i) {
            // Keep the yaw-only baseline independent of the 3D gap checks.
            const double start = scans[i - 1].seconds;
            const auto raw = levelTurnRadians(gyro, rates, start, scan.seconds, right);
            if (raw) yaw = *raw + bias.y() * (scan.seconds - start);
            const auto turn = rotationBetween(gyro, rates, bias, start, scan.seconds);
            if (turn) rotation = oakRotationToAtlas(turn->orientation);
        }
        out << scan.frame.sequence << ',' << scan.seconds - gyro.front().seconds << ',';
        if (yaw) out << *yaw;
        const std::array<Estimate, 3> estimates{
            baseline.update(scan.frame), guided.update(scan.frame, yaw), fixed.update(scan.frame, yaw)};
        for (const auto& estimate : estimates) writeEstimate(estimate);
        for (std::size_t k = 0; k < estimates.size(); ++k)
            writeMotion(out, estimates[k], previous[k]);
        const double dt = i ? scan.seconds - scans[i - 1].seconds : 0;
        for (std::size_t k = 0; k < estimates.size(); ++k) {
            const auto& estimate = estimates[k];
            const auto still = windows[k].update(estimate.pose.translation(), estimate.accepted(), dt, yaw);
            out << ',';
            if (still.has_value()) out << *still;
        }
        // Append the new tracker so the original three column groups retain their order.
        const auto keyed = keyframe.update(scan.frame, yaw);
        writeEstimate(keyed);
        writeMotion(out, keyed, keyPrevious);
        const auto still = keyWindow.update(keyed.pose.translation(), keyed.accepted(), dt, yaw);
        out << ',';
        if (still.has_value()) out << *still;
        out << ',' << keyed.overlap << ',';
        if (auto id = keyframe.referenceSequence()) out << *id;
        const auto& depths = scan.frame.meters;
        const auto valid = std::count_if(depths.begin(), depths.end(),
            [](double z) { return z > 0 && std::isfinite(z); });
        out << ',' << static_cast<double>(valid) / depths.size();
        for (const auto& estimate : estimates) out << ',' << estimate.rejection;
        out << ',' << keyed.rejection;
        const auto measured = full.updateWithRotation(scan.frame, rotation);
        writeEstimate(measured);
        writeMotion(out, measured, fullPrevious);
        const Eigen::Quaterniond q(measured.pose.linear());
        out << ',' << measured.rotationLocked << ',' << q.w() << ',' << q.x() << ','
            << q.y() << ',' << q.z() << ',' << measured.overlap << ',';
        if (auto id = full.referenceSequence()) out << *id;
        out << ',' << measured.rejection << '\n';
    }
}
}
