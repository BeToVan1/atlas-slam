#pragma once
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace atlas {
struct GyroSample {
    double seconds;
    double yRadPerSecond;
};

struct LevelTurn {
    double biasRadPerSecond;
    double rawRadians;
    double correctedRadians;
};

// For the 100 Hz OAK level-turn experiment. Hold still for the first five seconds.
inline LevelTurn estimateLevelTurn(const std::vector<GyroSample>& samples) {
    if (samples.empty() || samples.front().seconds != 0)
        throw std::invalid_argument("Expected a gyro recording starting at zero.");

    double sum = 0;
    std::size_t count = 0;
    for (const auto& sample : samples) {
        if (!std::isfinite(sample.seconds) || !std::isfinite(sample.yRadPerSecond))
            throw std::invalid_argument("Invalid gyro measurement.");
        if (sample.seconds < 5.0) {
            sum += sample.yRadPerSecond;
            ++count;
        }
    }
    if (samples.back().seconds <= 5.0)
        throw std::invalid_argument("Need data after the five-second calibration.");

    const double bias = sum / count;
    double raw = 0, corrected = 0;
    for (std::size_t i = 1; i < samples.size(); ++i) {
        const auto& previous = samples[i - 1];
        const auto& current = samples[i];
        const double dt = current.seconds - previous.seconds;
        // Don't interpolate across a stall of more than five nominal periods.
        if (dt <= 0 || dt > 0.05)
            throw std::invalid_argument("Gyro timestamps must increase with gaps at most 50 ms.");
        const double average = (previous.yRadPerSecond + current.yRadPerSecond) / 2.0;
        // Right turns produced negative sensor Y on our OAK. ATLAS uses positive yaw.
        raw -= average * dt;
        corrected -= (average - bias) * dt;
    }
    return {bias, raw, corrected};
}
}
