#pragma once
#include <Eigen/Core>
#include <cmath>
#include <deque>
#include <optional>

namespace atlas {
// Experimental limits for the 10 Hz comparison stream. No effect on tracking.
class StillnessWindow {
    static constexpr double maxStepMeters = .006;
    static constexpr double maxYawDegreesPerSecond = .15;
    static constexpr double maxNetMeters = .030;
    static constexpr std::size_t intervals = 10;
    std::deque<Eigen::Vector3d> positions;

public:
    // Empty means insufficient continuous evidence, false means the window failed a check.
    std::optional<bool> update(const Eigen::Vector3d& position, bool accepted,
                               double dt, std::optional<double> yawRadians) {
        if (!accepted || !position.allFinite()) {
            positions.clear();
            return std::nullopt;
        }
        // Restart at this position if either the gyro or the expected cadence is missing.
        if (!yawRadians || !std::isfinite(*yawRadians) || !std::isfinite(dt) ||
            dt < .08 || dt > .12) {
            positions.clear();
        }
        if (!positions.empty()) {
            const double step = (position - positions.back()).norm();
            const double yawRate = std::abs(*yawRadians) * 180.0 / std::acos(-1.) / dt;
            if (step > maxStepMeters || yawRate > maxYawDegreesPerSecond) {
                positions.clear();
                positions.push_back(position);
                return false;
            }
        }
        positions.push_back(position);
        if (positions.size() <= intervals) return std::nullopt;
        const double net = (positions.back() - positions.front()).norm();
        positions.pop_front();
        return net <= maxNetMeters;
    }
};
}
