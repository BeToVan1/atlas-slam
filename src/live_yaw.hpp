#pragma once
#include "gyro_calibration.hpp"

namespace atlas {
// All calls run on the camera thread. Gyro and depth share the device clock.
class LiveYaw {
    CalibrationAttempts calibration;
    std::vector<SensorStamp> stamps;
    std::vector<Rates> rates;
    double bias = 0;
    std::optional<double> previousDepth;

public:
    bool ready() const { return calibration.passed; }
    bool covers(double seconds) const {
        return ready() && !stamps.empty() && stamps.back().seconds >= seconds;
    }

    void push(SensorStamp stamp, Rates rate, std::ostream& log) {
        if (ready()) {
            if (!std::isfinite(stamp.seconds) || !std::isfinite(rate[1]))
                throw std::runtime_error("Invalid live gyro measurement.");
            if (!stamps.empty() && (stamp.sequence != stamps.back().sequence + 1 ||
                stamp.seconds <= stamps.back().seconds ||
                stamp.seconds - stamps.back().seconds > maxGyroGap)) {
                // Start a new segment. Never integrate across a missing sample.
                stamps.clear();
                rates.clear();
            }
        }
        stamps.push_back(stamp);
        rates.push_back(rate);
        if (ready() || stamp.seconds < stamps.front().seconds + 5.) return;
        const auto check = checkCalibration(stamps, rates);
        log << check << '\n';
        calibration.finish(check);
        if (ready()) {
            bias = stationaryBiasY(stamps, rates);
            log << "ATLAS_STATUS Calibration passed. Waiting for the first map frame.\n";
        } else {
            stamps.clear();
            rates.clear();
            log << "ATLAS_STATUS Hold still. Retrying gyro calibration ("
                << calibration.attempt << "/" << CalibrationAttempts::limit << ").\n";
        }
    }

    std::optional<double> atDepth(double seconds) {
        if (!covers(seconds)) throw std::logic_error("Gyro has not reached the depth timestamp.");
        if (previousDepth && seconds <= *previousDepth)
            throw std::runtime_error("Non-increasing live depth timestamp.");
        std::optional<double> yaw;
        if (previousDepth) {
            std::size_t right = 0;
            const auto raw = levelTurnRadians(stamps, rates, *previousDepth, seconds, right);
            if (raw) yaw = *raw + bias * (seconds - *previousDepth);
        }
        previousDepth = seconds;
        // Retain the sample immediately before the boundary for interpolation.
        const auto next = std::upper_bound(stamps.begin(), stamps.end(), seconds,
            [](double t, const SensorStamp& s) { return t < s.seconds; });
        if (next != stamps.begin()) {
            const auto discard = next - stamps.begin() - 1;
            stamps.erase(stamps.begin(), stamps.begin() + discard);
            rates.erase(rates.begin(), rates.begin() + discard);
        }
        return yaw;
    }
};
}
