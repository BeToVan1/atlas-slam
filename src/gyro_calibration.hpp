#pragma once
#include "frame_turn.hpp"
#include <ostream>

namespace atlas {
// Experimental limits for a physically supported OAK-D Lite at 100 Hz.
struct CalibrationCheck {
    Rates meanDeg{}, spreadDeg{};
    bool measured = false;
    const char* failure = nullptr;
    bool passed() const { return failure == nullptr; }
};

// Check the same first five device seconds used by gyroBias. The sample at
// or after the cutoff confirms coverage but is excluded from the average.
inline CalibrationCheck checkCalibration(const std::vector<SensorStamp>& stamps,
                                         const std::vector<Rates>& rates) {
    constexpr double maxSpread = .50, maxMean = .60;  // degrees per second
    const double degrees = 180. / std::acos(-1.);
    CalibrationCheck result;
    if (stamps.empty() || rates.size() != stamps.size())
        throw std::invalid_argument("Expected matching timestamps and gyro rates.");
    const double cutoff = stamps.front().seconds + 5.;
    std::size_t count = 0;
    for (; count < stamps.size(); ++count) {
        const auto& sample = stamps[count];
        if (!std::isfinite(sample.seconds) || (count &&
            (sample.sequence - stamps[count-1].sequence != 1 ||
             sample.seconds <= stamps[count-1].seconds ||
             sample.seconds - stamps[count-1].seconds > maxGyroGap))) {
            result.failure = "gyro timing gap";
            return result;
        }
        if (sample.seconds >= cutoff) break;
        for (int axis = 0; axis < 3; ++axis) {
            const double rate = rates[count][axis];
            if (!std::isfinite(rate)) {
                result.failure = "invalid gyro rate";
                return result;
            }
            result.meanDeg[axis] += rate * degrees;
        }
    }
    if (count == stamps.size() || count < 450) {
        result.failure = "incomplete five-second window";
        return result;
    }
    result.measured = true;
    for (int axis = 0; axis < 3; ++axis) {
        result.meanDeg[axis] /= count;
        double squared = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const double difference = rates[i][axis] * degrees - result.meanDeg[axis];
            squared += difference * difference;
        }
        result.spreadDeg[axis] = std::sqrt(squared / count);
        if (std::abs(result.meanDeg[axis]) > maxMean) result.failure = "mean rate too high";
        if (result.spreadDeg[axis] > maxSpread) result.failure = "gyro variation too high";
    }
    return result;
}

// A failed window must never contribute samples to the next bias estimate.
struct CalibrationAttempts {
    static constexpr int limit = 3;
    int attempt = 1;
    bool passed = false;

    void finish(const CalibrationCheck& check) {
        if (check.passed()) {
            passed = true;
        } else if (attempt == limit) {
            throw std::runtime_error("Calibration failed three times. Support the camera and retry.");
        } else {
            ++attempt;
        }
    }
};

inline std::ostream& operator<<(std::ostream& out, const CalibrationCheck& check) {
    if (check.passed()) out << "Calibration passed";
    else out << "Calibration failed (" << check.failure << ')';
    if (check.measured) {
        out << " | XYZ mean (deg/s)";
        for (double value : check.meanDeg) out << ' ' << value;
        out << " | standard deviation";
        for (double value : check.spreadDeg) out << ' ' << value;
    }
    return out;
}
}
