#include "rotation3d.hpp"
#include "geometry3d.hpp"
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
    // Compare the effects on all three basis vectors, since q and -q encode
    // the same rotation. cameraPose takes degrees and positive pitch means up.
    auto matchesPose = [](const Eigen::Quaterniond& sensor, double yaw, double pitch, double roll) {
        const auto expected = atlas::cameraPose(Vector3d::Zero(), yaw, pitch, roll);
        const auto mapped = atlas::oakRotationToAtlas(sensor);
        return mapped.toRotationMatrix().isApprox(expected.linear(), 1e-10);
    };
    if (!matchesPose(Eigen::Quaterniond::Identity(), 0, 0, 0)) return 6;
    if (!matchesPose(right.orientation, 90, 0, 0) || !matchesPose(mixed, 90, 90, 0)) return 7;
    for (double sign : {-1., 1.}) {
        const double degrees = sign * 45;
        const double radians = sign * halfPi / 2;
        auto turn = [radians](Vector3d axis) {
            return Eigen::Quaterniond(Eigen::AngleAxisd(radians, axis));
        };
        const auto yaw = turn(-Vector3d::UnitY());
        const auto pitch = turn(Vector3d::UnitX());
        const auto roll = turn(Vector3d::UnitZ());
        if (!matchesPose(yaw, degrees, 0, 0)) return 8;
        if (!matchesPose(pitch, 0, degrees, 0)) return 9;
        if (!matchesPose(roll, 0, 0, degrees)) return 10;
        if (!matchesPose(yaw * pitch * roll, degrees, degrees, degrees)) return 11;
    }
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
