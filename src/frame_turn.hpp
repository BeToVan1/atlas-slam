#pragma once
#include "sensor_timing.hpp"
#include <array>

namespace atlas {
using Rates = std::array<double, 3>;

struct GyroWindow {
    double depthSeconds;
    Rates bias;
    std::vector<SensorStamp> stamps;
    std::vector<Rates> rates;
};

// Both replay and the paired tracker experiment require a stationary start.
inline double stationaryBiasY(const std::vector<SensorStamp>& gyro, const std::vector<Rates>& rates) {
    if (gyro.empty() || gyro.size() != rates.size()) throw std::invalid_argument("Invalid gyro input.");
    const double cutoff = gyro.front().seconds + 5;
    double bias = 0;
    std::size_t count = 0;
    while (count < gyro.size() && gyro[count].seconds < cutoff) {
        if (count && gyro[count].seconds - gyro[count - 1].seconds > atlas::maxGyroGap)
            throw std::runtime_error("Gap during gyro calibration.");
        bias += rates[count][1];
        ++count;
    }
    if (count == gyro.size() || cutoff - gyro[count - 1].seconds > atlas::maxGyroGap)
        throw std::runtime_error("Need five seconds of stationary calibration.");
    return bias / count;
}

// Input streams are validated once by the caller. Reuse right across consecutive intervals.
inline std::optional<double> levelTurnRadians(const std::vector<SensorStamp>& gyro,
                                               const std::vector<Rates>& rates,
                                               double start, double end, std::size_t& right) {
    if (gyro.size() != rates.size() || !(start < end))
        throw std::invalid_argument("Invalid gyro data or depth interval.");
    const auto first = findBracket(gyro, start, right);
    if (!first) return std::nullopt;

    // Clip each gyro segment to the depth interval, including both partial ends.
    double angle = 0;
    if (first->left == first->right) ++right;
    while (right < gyro.size()) {
        const double t0 = gyro[right - 1].seconds, t1 = gyro[right].seconds;
        if (t1 - t0 > maxGyroGap) return std::nullopt;
        const double a = std::max(start, t0), b = std::min(end, t1);
        const double y0 = rates[right - 1][1], y1 = rates[right][1];
        const double va = interpolateRate(y0, y1, interpolationFraction(t0, t1, a));
        const double vb = interpolateRate(y0, y1, interpolationFraction(t0, t1, b));
        // Raw sensor Y is negative for a level right turn.
        angle -= (va + vb) * 0.5 * (b - a);
        if (t1 >= end) return angle;
        ++right;
    }
    return std::nullopt;
}
}
