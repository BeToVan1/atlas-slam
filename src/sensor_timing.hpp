#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace atlas {
struct SensorStamp {
    std::int64_t sequence;
    double seconds;
};

struct StreamStats {
    double hz;
    std::int64_t missing;
    double maxGap;
};

inline StreamStats measureStream(const std::vector<SensorStamp>& stamps) {
    if (stamps.size() < 2) throw std::runtime_error("Need at least two samples per sensor.");
    double maxGap = 0;
    for (std::size_t i = 1; i < stamps.size(); ++i) {
        const double dt = stamps[i].seconds - stamps[i - 1].seconds;
        if (!std::isfinite(dt) || dt <= 0 || stamps[i].sequence <= stamps[i - 1].sequence)
            throw std::runtime_error("Non-increasing or invalid sensor time or sequence.");
        maxGap = std::max(maxGap, dt);
    }
    const auto intervals = static_cast<std::int64_t>(stamps.size() - 1);
    return {intervals / (stamps.back().seconds - stamps.front().seconds),
            stamps.back().sequence - stamps.front().sequence - intervals, maxGap};
}

inline double interpolationFraction(double t0, double t1, double t) {
    if (!std::isfinite(t0) || !std::isfinite(t1) || !std::isfinite(t) ||
        t1 <= t0 || t < t0 || t > t1)
        throw std::invalid_argument("Expected a time between two increasing timestamps.");
    return (t - t0) / (t1 - t0);
}

inline double interpolateRate(double v0, double v1, double alpha) {
    return v0 + alpha * (v1 - v0);
}

inline constexpr double maxGyroGap = 0.021;  // Seconds at nominal 100 Hz.

struct GyroBracket {
    std::size_t left, right;
    double alpha;
};

// Both streams must already be validated by measureStream. Advance only forward.
inline std::optional<GyroBracket> findBracket(const std::vector<SensorStamp>& gyro,
                                              double t, std::size_t& right) {
    while (right < gyro.size() && gyro[right].seconds < t) ++right;
    if (right == gyro.size()) return std::nullopt;
    if (gyro[right].seconds == t) return GyroBracket{right, right, 0};
    if (right == 0) return std::nullopt;
    const double t0 = gyro[right - 1].seconds;
    const double t1 = gyro[right].seconds;
    // Allow two nominal 100 Hz periods plus 1 ms of jitter.
    if (t1 - t0 > maxGyroGap) return std::nullopt;
    return GyroBracket{right - 1, right, interpolationFraction(t0, t1, t)};
}

struct TimingReport {
    StreamStats depth, gyro;
    double overlap;
    std::size_t covered;
};

// Look for gyro readings on both sides of each depth timestamp, on one device clock.
inline TimingReport checkTiming(const std::vector<SensorStamp>& depth,
                                const std::vector<SensorStamp>& gyro) {
    const auto d = measureStream(depth);
    const auto g = measureStream(gyro);
    const double start = std::max(depth.front().seconds, gyro.front().seconds);
    const double end = std::min(depth.back().seconds, gyro.back().seconds);
    std::size_t covered = 0, right = 0;
    for (const auto& frame : depth) {
        if (findBracket(gyro, frame.seconds, right)) ++covered;
    }
    return {d, g, std::max(0.0, end - start), covered};
}
}
