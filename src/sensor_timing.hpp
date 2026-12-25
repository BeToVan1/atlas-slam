#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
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
    std::size_t covered = 0, right = 1;
    for (const auto& frame : depth) {
        while (right < gyro.size() && gyro[right].seconds < frame.seconds) ++right;
        if (right == gyro.size()) break;
        const double leftTime = gyro[right - 1].seconds;
        // Allow up to two nominal 100 Hz periods, including timestamp jitter.
        if (leftTime <= frame.seconds && gyro[right].seconds - leftTime <= 0.021)
            ++covered;
    }
    return {d, g, std::max(0.0, end - start), covered};
}
}
