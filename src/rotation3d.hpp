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

// Validate the stream once. Gaps after calibration affect only intervals crossing them.
inline Eigen::Vector3d gyroBias(const std::vector<SensorStamp>& stamps,
                                const std::vector<Rates>& rates) {
    measureStream(stamps);
    if (rates.size() != stamps.size())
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
            if (i && (stamps[i].seconds - stamps[i-1].seconds > maxGyroGap ||
                      stamps[i].sequence - stamps[i-1].sequence != 1))
                throw std::invalid_argument("Gap during gyro calibration.");
            bias += rate;
            ++count;
        }
    }
    if (!count || start - stamps[count-1].seconds > maxGyroGap)
        throw std::invalid_argument("Incomplete gyro calibration.");
    return bias / static_cast<double>(count);
}

// Use the same validated stream as gyroBias. Both boundaries use device time.
inline std::optional<GyroRotation> rotationBetween(
    const std::vector<SensorStamp>& stamps, const std::vector<Rates>& rates,
    const Eigen::Vector3d& bias, double start, double end) {
    if (stamps.empty() || rates.size() != stamps.size() || !(start < end) ||
        start < stamps.front().seconds || end > stamps.back().seconds)
        return std::nullopt;

    // First sample strictly after start. Its predecessor brackets the left edge.
    const auto next = std::upper_bound(stamps.begin(), stamps.end(), start,
        [](double t, const SensorStamp& sample) { return t < sample.seconds; });
    GyroRotation result;
    for (std::size_t i = next - stamps.begin(); i < stamps.size(); ++i) {
        const double t0 = stamps[i-1].seconds, t1 = stamps[i].seconds;
        if (t1 - t0 > maxGyroGap || stamps[i].sequence - stamps[i-1].sequence != 1)
            return std::nullopt;
        const double left = std::max(t0, start), right = std::min(t1, end);
        const Eigen::Vector3d a(rates[i-1].data()), b(rates[i].data());
        const Eigen::Vector3d first = a + interpolationFraction(t0, t1, left) * (b - a);
        const Eigen::Vector3d last = a + interpolationFraction(t0, t1, right) * (b - a);
        const Eigen::Vector3d delta = ((first + last) * .5 - bias) * (right - left);
        result.levelTurn -= delta.y();
        const double angle = delta.norm();
        if (angle > 0) {
            // Each new rotation is expressed in the moving sensor frame.
            const Eigen::AngleAxisd step(angle, delta / angle);
            result.orientation = (result.orientation * step).normalized();
        }
        if (t1 >= end) return result;
    }
    return std::nullopt;
}

// The consumer clock advances only when the tracker receives a depth frame.
class LiveRotation {
    std::optional<double> previous;
public:
    std::optional<Eigen::Quaterniond> next(const GyroWindow* window) {
        if (!window) {
            previous.reset();
            return std::nullopt;
        }
        const auto start = previous;
        previous = window->depthSeconds;
        if (!start) return std::nullopt;
        const auto turn = rotationBetween(window->stamps, window->rates,
            Eigen::Vector3d(window->bias.data()), *start, window->depthSeconds);
        if (!turn) return std::nullopt;
        return oakRotationToAtlas(turn->orientation);
    }
};

inline GyroRotation integrateRotation(const std::vector<SensorStamp>& stamps,
                                      const std::vector<Rates>& rates) {
    const auto bias = gyroBias(stamps, rates);
    const auto result = rotationBetween(stamps, rates, bias, stamps.front().seconds + 5,
                                        stamps.back().seconds);
    if (!result) throw std::invalid_argument("Incomplete gyro stream.");
    return *result;
}
}
