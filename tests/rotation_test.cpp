#include "rotation3d.hpp"
#include "geometry3d.hpp"
#include <limits>
#include "live_yaw.hpp"
#include <sstream>

int main() {
    using Eigen::Vector3d;
    const double halfPi = std::acos(-1.) / 2;
    std::vector<atlas::SensorStamp> stamps;
    std::vector<atlas::Rates> rates;
    for (int i = 0; i <= 700; ++i) {
        stamps.push_back({i, 3. + i / 100.});
        rates.push_back({.01, -.02, .03});
    }
    // Deliver only the first and last depth frames, retaining the entire
    // noncommuting two-axis turn even though intermediate depth frames drop.
    atlas::LiveYaw source;
    atlas::LiveRotation consumer;
    std::ostringstream log;
    for (int i = 0; i <= 700; ++i) {
        atlas::Rates rate{.001, -.002, .003};
        if (i > 500 && i < 600) rate[1] -= halfPi / .99;
        if (i > 600 && i < 700) rate[0] += halfPi / .99;
        source.push(stamps[i], rate, log);
        if (i >= 500 && i % 5 == 0) {
            source.atDepth(stamps[i].seconds);
            const auto window = source.snapshot();
            if (i == 500 && consumer.next(&window)) return 16;
            if (i == 700) {
                const auto turn = consumer.next(&window);
                const Eigen::Quaterniond expected = Eigen::AngleAxisd(halfPi, Vector3d::UnitY())
                                                  * Eigen::AngleAxisd(-halfPi, Vector3d::UnitX());
                if (!turn || turn->angularDistance(expected) > 1e-9) return 17;
            }
        }
    }
    // A missing gyro sample invalidates the crossing only.
    for (int i = 702; i <= 705; ++i)
        source.push({i, 3. + i / 100.}, {.001, -.002, .003}, log);
    source.atDepth(10.03);
    const auto broken = source.snapshot();
    if (consumer.next(&broken)) return 18;
    source.atDepth(10.04);
    const auto recovered = source.snapshot();
    const auto afterGap = consumer.next(&recovered);
    if (!afterGap || afterGap->angularDistance(Eigen::Quaterniond::Identity()) > 1e-9) return 19;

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
    const auto bias = atlas::gyroBias(stamps, rates);
    auto interval = [&](double a, double b) {
        return atlas::rotationBetween(stamps, rates, bias, a, b);
    };
    const auto first = interval(8, 8.333), last = interval(8.333, 10);
    if (!first || !last || (first->orientation * last->orientation).angularDistance(mixed) > 1e-10)
        return 12;
    const auto still = interval(4, 4.01);
    if (!still || still->orientation.angularDistance(Eigen::Quaterniond::Identity()) > 1e-10 ||
        interval(2.99, 3.01) || interval(9.9, 10.01) || interval(5, 5)) return 13;
    // Clip both ends inside a single segment ramping from 0 to 10 rad/s.
    const std::vector<atlas::SensorStamp> ramp{{0, 0}, {1, .01}};
    const std::vector<atlas::Rates> values{{0, 0, 0}, {0, -10, 0}};
    const auto clipped = atlas::rotationBetween(ramp, values, Vector3d::Zero(), .002, .006);
    if (!clipped || std::abs(clipped->levelTurn - .016) > 1e-12 ||
        !matchesPose(clipped->orientation, .016 * 90 / halfPi, 0, 0)) return 14;
    // Drop a sample. Unaffected intervals on either side should still work.
    auto gap = stamps;
    auto partial = rates;
    gap.erase(gap.begin() + 550);
    partial.erase(partial.begin() + 550);
    const auto calibrated = atlas::gyroBias(gap, partial);
    if (atlas::rotationBetween(gap, partial, calibrated, 8.4, 8.6) ||
        !atlas::rotationBetween(gap, partial, calibrated, 8, 8.49) ||
        !atlas::rotationBetween(gap, partial, calibrated, 8.51, 9)) return 15;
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
