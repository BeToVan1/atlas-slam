#pragma once
#include "frame_turn.hpp"
#include <Eigen/Geometry>

namespace atlas {
// Sensor coordinates only. No camera mounting transform is assumed.
struct GyroRotation {
    Eigen::Quaterniond orientation = Eigen::Quaterniond::Identity();
    double levelTurn = 0;  // Existing right-positive Y-only estimate, radians.
};

// OAK-D Lite raw gyro trials suggest (-X, -Y, +Z) for ATLAS rotation axes.
// For this proper axis change, conjugating a rotation by a half-turn about Z
// leaves its scalar part unchanged and flips the first two vector components.
// Apply once to a relative rotation, never to a point or an already mapped turn.
inline Eigen::Quaterniond oakRotationToAtlas(const Eigen::Quaterniond& sensor) {
    return {sensor.w(), -sensor.x(), -sensor.y(), sensor.z()};
}

inline GyroRotation integrateRotation(const std::vector<SensorStamp>& stamps,
                                      const std::vector<Rates>& rates) {
    const auto stats = measureStream(stamps);
    if (rates.size() != stamps.size() || stats.maxGap > maxGyroGap || stats.missing)
        throw std::invalid_argument("Incomplete gyro stream.");
    const double start = stamps.front().seconds + 5;
    if (stamps.back().seconds <= start)
        throw std::invalid_argument("Need measurements after five seconds of calibration.");

    Eigen::Vector3d bias = Eigen::Vector3d::Zero();
    std::size_t count = 0;
    for (std::size_t i = 0; i < stamps.size(); ++i) {
        const Eigen::Vector3d rate(rates[i].data());
        if (!rate.allFinite()) throw std::invalid_argument("Invalid gyro rate.");
        if (stamps[i].seconds < start) {
            bias += rate;
            ++count;
        }
    }
    bias /= static_cast<double>(count);

    GyroRotation result;
    for (std::size_t i = count; i < stamps.size(); ++i) {
        const double t0 = stamps[i-1].seconds, t1 = stamps[i].seconds;
        if (t1 <= start) continue;
        // Clip the first interval when calibration ends between samples.
        const double left = std::max(t0, start);
        const double alpha = interpolationFraction(t0, t1, left);
        const Eigen::Vector3d a(rates[i-1].data()), b(rates[i].data());
        const Eigen::Vector3d first = a + alpha * (b - a);
        const Eigen::Vector3d delta = ((first + b) * .5 - bias) * (t1 - left);
        result.levelTurn -= delta.y();
        const double angle = delta.norm();
        if (angle == 0) continue;
        // Rates are measured in the moving sensor frame, so append on the right.
        const Eigen::AngleAxisd step(angle, delta / angle);
        result.orientation = (result.orientation * step).normalized();
    }
    return result;
}
}
