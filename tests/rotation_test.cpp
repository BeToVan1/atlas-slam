#include "rotation3d.hpp"
#include <limits>

int main() {
    using Eigen::Vector3d;
    const double halfPi = std::acos(-1.) / 2;
    std::vector<atlas::SensorStamp> stamps;
    std::vector<atlas::Rates> rates;
    for (int i = 0; i <= 700; ++i) {
        stamps.push_back({i, 3. + i / 100.});
        rates.push_back({.01, -.02, .03});
    }
    auto replay = [&] { return atlas::integrateRotation(stamps, rates); };
    if (Eigen::AngleAxisd(replay().orientation).angle() > 1e-10) return 1;
    // Zero endpoints and 99 interior samples give exactly one quarter turn.
    for (int i = 501; i < 600; ++i) rates[i][1] -= halfPi / .99;
    const auto right = replay();
    if (std::abs(right.levelTurn - halfPi) > 1e-10 ||
        !(right.orientation * Vector3d::UnitZ()).isApprox(-Vector3d::UnitX(), 1e-10)) return 2;
    // Local X now points along initial Z. Reversing multiplication fails this check.
    for (int i = 601; i < 700; ++i) rates[i][0] += halfPi / .99;
    const auto mixed = replay().orientation;
    if (!(mixed * Vector3d::UnitY()).isApprox(-Vector3d::UnitX(), 1e-10) ||
        std::abs(mixed.norm() - 1) > 1e-12) return 3;
    auto rejected = [&] {
        try { replay(); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    stamps.back().seconds += .1;
    if (!rejected()) return 4;
    stamps.back().seconds = 10;
    rates.back()[2] = std::numeric_limits<double>::quiet_NaN();
    if (!rejected()) return 5;
}
