#include "gyro.hpp"
#include <limits>

void near(double actual, double expected) {
    if (!(std::abs(actual - expected) < 1e-10))
        throw std::runtime_error("Unexpected gyro result.");
}

void reject(const std::vector<atlas::GyroSample>& samples) {
    try {
        atlas::estimateLevelTurn(samples);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Accepted invalid samples.");
}

int main() {
    std::vector<atlas::GyroSample> data;
    reject(data);
    for (int i = 0; i <= 500; ++i) data.push_back({i / 100.0, 0.25});
    reject(data);
    data.push_back({5.01, 0.25});
    const auto still = atlas::estimateLevelTurn(data);
    near(still.biasRadPerSecond, 0.25);
    near(still.rawRadians, -5.01 * 0.25);
    near(still.correctedRadians, 0);

    // Unequal time steps and a ramp distinguish trapezoids from endpoint sums.
    data.push_back({5.03, -1.75});
    near(atlas::estimateLevelTurn(data).correctedRadians, 0.02);
    data.back().yRadPerSecond = 2.25;
    near(atlas::estimateLevelTurn(data).correctedRadians, -0.02);
    data.back().seconds = 5.01;
    reject(data);
    data.back().seconds = 5.1;
    reject(data);
    data.back() = {5.02, std::numeric_limits<double>::quiet_NaN()};
    reject(data);
}
