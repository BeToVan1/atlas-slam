#include "sensor_timing.hpp"

void check(bool ok) {
    if (!ok) throw std::runtime_error("Unexpected timing result.");
}

int main() {
    using namespace atlas;
    std::vector<SensorStamp> depth{{10, 1.005}, {11, 1.035}, {12, 1.065}};
    std::vector<SensorStamp> gyro;
    for (int i = 0; i <= 7; ++i) gyro.push_back({i, 1 + i * 0.01});
    check(interpolationFraction(20, 60, 20) == 0);
    check(interpolationFraction(20, 60, 60) == 1);
    check(interpolateRate(40, 80, interpolationFraction(20, 60, 30)) == 50);
    check(interpolateRate(-4, -8, 0.5) == -6);
    try {
        interpolationFraction(10, 10, 10);
        return 1;
    } catch (const std::invalid_argument&) {}
    std::size_t right = 0;
    check(!findBracket(gyro, 0.9, right));
    auto exact = findBracket(gyro, 1.0, right);
    check(exact && exact->left == 0 && exact->right == 0);
    auto middle = findBracket(gyro, 1.035, right);
    check(middle && middle->left == 3 && middle->right == 4 &&
          std::abs(middle->alpha - 0.5) < 1e-10);
    check(!findBracket(gyro, 1.2, right));
    auto result = checkTiming(depth, gyro);
    check(result.covered == 3 && std::abs(result.overlap - .06) < 1e-9);
    check(std::abs(result.gyro.hz - 100) < 1e-8 && result.gyro.missing == 0);
    gyro.erase(gyro.begin() + 3, gyro.begin() + 5);
    result = checkTiming(depth, gyro);
    check(result.covered == 2 && result.gyro.missing == 2);
    for (auto& sample : gyro) sample.seconds += 10;
    result = checkTiming(depth, gyro);
    check(result.overlap == 0 && result.covered == 0);
    gyro[1].seconds = gyro[0].seconds;
    try {
        checkTiming(depth, gyro);
    } catch (const std::runtime_error&) {
        return 0;
    }
    return 1;
}
