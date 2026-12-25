#include "frame_turn.hpp"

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
    // A triangular pulse has zero endpoint rates but nonzero integrated rotation.
    std::vector<Rates> rates(gyro.size(), Rates{0, 0, 0});
    rates[1][1] = -2;
    std::size_t cursor = 0;
    check(std::abs(levelTurnRadians(gyro, rates, 1, 1.02, cursor).value() - .02) < 1e-10);
    cursor = 0;
    const auto part1 = levelTurnRadians(gyro, rates, 1.005, 1.008, cursor);
    const auto part2 = levelTurnRadians(gyro, rates, 1.008, 1.015, cursor);
    check(std::abs(part1.value() + part2.value() - .015) < 1e-10);
    check(!levelTurnRadians(gyro, rates, 1.015, 1.2, cursor));
    auto result = checkTiming(depth, gyro);
    check(result.covered == 3 && std::abs(result.overlap - .06) < 1e-9);
    check(std::abs(result.gyro.hz - 100) < 1e-8 && result.gyro.missing == 0);
    gyro.erase(gyro.begin() + 3, gyro.begin() + 5);
    rates.resize(gyro.size());
    cursor = 0;
    check(!levelTurnRadians(gyro, rates, 1.01, 1.06, cursor));
    check(levelTurnRadians(gyro, rates, 1.06, 1.07, cursor).value() == 0);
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
