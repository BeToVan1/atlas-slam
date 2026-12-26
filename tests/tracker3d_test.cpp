#include "compare_turn.hpp"
#include <sstream>
#include "simulated_camera.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using atlas::Pose3D;
using atlas::cameraPose;

struct Errors {
    int count = 0;
    double squared = 0, peak = 0, angle = 0;

    void add(const Pose3D& actual, const Pose3D& expected) {
        const double distance = (actual.translation() - expected.translation()).norm();
        const double degrees = Eigen::AngleAxisd(expected.linear().transpose() *
                                                actual.linear()).angle() * 180 / std::acos(-1.);
        if (!std::isfinite(distance + degrees)) throw std::runtime_error("Non-finite pose");
        ++count;
        squared += distance * distance;
        peak = std::max(peak, distance);
        angle = std::max(angle, degrees);
    }

    void report(const char* name, double limit, double degrees) const {
        std::cout << name << " (" << count << " frames): RMS " << 100 * std::sqrt(squared / count)
                  << " cm, peak " << 100 * peak << " cm, peak rotation " << angle << " deg\n";
        if (peak > limit || angle > degrees) throw std::runtime_error("Trajectory error too large");
    }
};

// Render independent images, including surfaces appearing and disappearing.
DepthFrame render(const Pose3D& camera, int sequence) {
    DepthFrame frame{static_cast<std::uint64_t>(sequence), 64, 48, {40,40,32,24}, {}};
    const auto& eye = camera.translation();
    for (int y = 0; y < frame.height; ++y) {
        for (int x = 0; x < frame.width; ++x) {
            const auto p = makePoint(x, y, 1, frame.intrinsics);
            const Eigen::Vector3d ray = camera.linear() * Eigen::Vector3d(p.x, p.y, p.z);
            frame.meters.push_back(nearestDepth({eye.x(), eye.y(), eye.z()},
                                               {ray.x(), ray.y(), ray.z()}));
        }
    }
    return frame;
}

int main() try {
    using State = atlas::TrackingState;
    std::optional<Eigen::Vector3d> previous;
    std::ostringstream motion;
    atlas::Estimate e{cameraPose({1,2,3}, 90,0,0), 1, 0};
    atlas::writeMotion(motion, e, previous);
    e.pose.translation() = Eigen::Vector3d(-1,2,4);
    atlas::writeMotion(motion, e, previous);
    if (motion.str() != ",1,2,3,,,,-1,2,4,-2,0,1") return 32;
    motion.str("");
    e.state = State::Lost;
    atlas::writeMotion(motion, e, previous);
    if (motion.str() != ",,,,,," || previous) return 33;
    motion.str("");
    e.state = State::Recovered;
    atlas::writeMotion(motion, e, previous);
    if (motion.str() != ",-1,2,4,,,") return 34;
    SimulatedCamera camera;
    camera.start();
    atlas::Tracker3D tracker;
    Errors walk;
    Pose3D origin = Pose3D::Identity();
    while (auto frame = camera.capture()) {
        const auto estimate = tracker.update(*frame);
        const auto p = roomPose(walk.count);
        const auto truth = cameraPose({p.x,p.y,p.z}, p.yawDegrees, 0, 0);
        if (!walk.count) origin = truth;
        walk.add(estimate.pose, origin.inverse() * truth);
        if (!estimate.accepted()) return 1;
        if (estimate.state == State::Assisted) std::cout << "Motion assisted frame " << frame->sequence << '\n';
    }
    camera.stop();
    if (walk.count != 36) throw std::runtime_error("Incomplete walk");
    walk.report("Room walk", .06, .6);

    atlas::Tracker3D handheld;
    Errors mixed;
    const auto start = cameraPose({-.7,1.4,-1.5}, 12, -4, 3);
    for (int i = 0; i < 9; ++i) {
        const auto relative = cameraPose({.025*i, .015*i, .02*i}, i, .8*i, -.65*i);
        const auto estimate = handheld.update(render(start * relative, i));
        if (!estimate.accepted()) return 1;
        mixed.add(estimate.pose, relative);
    }
    mixed.report("Six-axis walk", .04, .8);

    // Same depth data for both trackers. The simulated gyro underestimates by 2%.
    for (double turn : {1., 5., 10., 15., 20., -15.}) {
        atlas::Tracker3D baseline, guided;
        const auto first = render(start, 0);
        const auto truth = cameraPose({0,0,0}, turn, 0, 0);
        const auto second = render(start * truth, 1);
        if (!baseline.update(first).accepted() || !guided.update(first).accepted()) return 17;
        const auto plain = baseline.update(second);
        const auto aided = guided.update(second, .98 * turn * std::acos(-1.) / 180.);
        Errors before, after;
        before.add(plain.pose, truth);
        after.add(aided.pose, truth);
        std::cout << "Turn " << turn << " deg. Baseline vs gyro: accepted " << plain.accepted()
                  << "/" << aided.accepted() << ", angular error " << before.angle << "/"
                  << after.angle << " deg, translation " << before.peak << "/" << after.peak << " m\n";
        if (!aided.accepted() || after.angle > 1 || after.peak > .05) return 18;
    }

    // Run calibration, integration and all four ICP paths on a synchronized synthetic pair.
    std::vector<atlas::SensorStamp> gyro;
    std::vector<atlas::Rates> rates;
    const double turnRad = 20 * std::acos(-1.) / 180.;
    for (int i = 0; i <= 511; ++i) {
        gyro.push_back({i, i / 100.});
        rates.push_back({0, .03 - (i >= 501 ? .98 * turnRad / .1 : 0.), 0});
    }
    std::ostringstream csv;
    atlas::compareTurn({{5.01, render(start, 0)},
                        {5.11, render(start * cameraPose({0,0,0}, 20,0,0), 1)}}, gyro, rates, csv);
    std::istringstream rows(csv.str());
    std::string line;
    for (int i = 0; i < 3; ++i) if (!std::getline(rows, line)) return 19;
    std::istringstream last(line);
    // A rejected tracker leaves empty columns, so parse without collapsing delimiters.
    double columns[45];
    for (int index = 0; index < 45; ++index) {
        std::string field;
        if (!std::getline(last, field, ',')) return 20;
        if (field.empty() && (index == 31 || index == 32 || index == 42)) return 35;
        columns[index] = field.empty() ? 0. : std::stod(field);
    }
    if (std::abs(columns[2] - .98 * turnRad) > 1e-5 || columns[6] != 1 ||
        std::abs(columns[7] - turnRad) > .01) return 21;

    std::string coverage;
    if (!std::getline(last, coverage, ',') || std::stod(coverage) < .4 || std::stod(coverage) > 1)
        return 44;
    // The simulated turn exceeds the yaw threshold for the accepted trackers.
    if (columns[31] || columns[32] || columns[42] || columns[33] != 1 ||
        std::abs(columns[34] - .98 * turnRad) > 1e-5 || columns[44] != 1) return 35;
    // On the first step from the origin, the signed step equals the new position.
    for (int i = 0; i < 3; ++i) {
        const int pos = 12 + 6 * i;
        const Eigen::Vector3d xyz(columns + pos), delta(columns + pos + 3);
        if (columns[3 + 3*i] && (!xyz.isApprox(delta) ||
            std::abs(xyz.norm() - columns[5 + 3*i]) > 1e-5)) return 31;
    }
    // The fixed tracker must keep even an imperfect gyro turn, not refine it back to 20.
    if (columns[9] != 1 || std::abs(columns[10] - .98 * turnRad) > 1e-5) return 22;
    std::cout << "20 deg simulated turn: constrained yaw " << columns[10] * 180 / std::acos(-1.)
              << " deg, translation " << columns[11] << " m\n";
    for (double yaw : {-10., 0., 10.}) {
        atlas::Tracker3D fixed(.04, atlas::YawMode::Fixed);
        const auto truth = cameraPose({.025, -.01, .03}, yaw, 2, -1);
        if (!fixed.update(render(start, 0)).accepted()) return 23;
        const double measured = yaw * std::acos(-1.) / 180.;
        const auto fit = fixed.update(render(start * truth, 1), measured);
        const auto forward = fit.pose.linear().col(2);
        if (!fit.accepted() || std::abs(std::atan2(forward.x(), forward.z()) - measured) > 1e-10)
            return 24;
        Errors errors;
        errors.add(fit.pose, truth);
        errors.report("Fixed yaw with tilt and translation", .015, .3);
    }

    // Check accumulation across a level quarter turn with accurate and biased readings.
    for (double scale : {1., .98}) {
        atlas::Tracker3D fixed(.04, atlas::YawMode::Fixed);
        const auto level = cameraPose({-.7,1.4,-1.5}, 0, 0, 0);
        for (int i = 0; i <= 90; ++i) {
            const auto turn = cameraPose({0,0,0}, i, 0, 0);
            const auto fit = fixed.update(render(level * turn, i), scale * std::acos(-1.) / 180.);
            if (!fit.accepted()) return 25;
            if (i == 90) {
                const auto forward = fit.pose.linear().col(2);
                const double heading = std::atan2(forward.x(), forward.z()) * 180 / std::acos(-1.);
                std::cout << "Quarter turn, gyro scale " << scale << ": " << heading
                          << " deg, displacement " << fit.pose.translation().norm() << " m\n";
                if (std::abs(heading - 90 * scale) > .1) return 26;
            }
        }
    }

    DepthFrame blank{0,64,48,{40,40,32,24},std::vector<double>(3072, 0)};
    // Missing gyro and recovery must both retain unconstrained registration.
    atlas::Tracker3D fallback(.04, atlas::YawMode::Fixed);
    const auto smallTurn = cameraPose({0,0,0}, 3, 0, 0);
    if (!fallback.update(render(start, 0)).accepted()) return 27;
    const auto noGyro = fallback.update(render(start * smallTurn, 1));
    if (!noGyro.accepted() || !noGyro.pose.linear().isApprox(smallTurn.linear(), .01)) return 28;
    if (fallback.update(blank).accepted()) return 29;
    const auto recovered = fallback.update(render(start, 3), std::acos(-1.));
    if (recovered.state != State::Recovered || !recovered.pose.linear().isIdentity(.01)) return 30;

    // Measure a paper-length move followed by a hold, with identical input for both trackers.
    const auto level = cameraPose({-.7,1.4,-1.5}, 0, 0, 0);
    atlas::Tracker3D successive(.04, atlas::YawMode::Fixed);
    atlas::Tracker3D keyed(.04, atlas::YawMode::Fixed, atlas::ReferenceMode::Keyframe);
    for (int i = 0; i <= 76; ++i) {
        const double z = .005 * std::min(i, 56);
        const auto scan = render(level * cameraPose({0,0,z}, 0,0,0), i);
        const auto a = successive.update(scan, 0.);
        const auto b = keyed.update(scan, 0.);
        if (!a.accepted() || !b.accepted() || std::abs(b.pose.translation().z() - z) > .02)
            return 36;
        if (i < 35 && keyed.referenceSequence() != 0) return 37;
        if (i == 56 || i == 76) {
            std::cout << "28 cm move, frame " << i << ": previous " << a.pose.translation().z()
                      << " m, keyed " << b.pose.translation().z() << " m, ref "
                      << keyed.referenceSequence().value() << '\n';
            if (keyed.referenceSequence().value() < 35 || keyed.referenceSequence().value() > 45)
                return 38;
        }
    }
    if (keyed.update(blank).accepted()) return 39;
    const auto resumed = keyed.update(render(level * cameraPose({0,0,.29}, 0,0,0), 78), 3.);
    if (resumed.state != State::Recovered || keyed.referenceSequence() != 78 ||
        std::abs(resumed.pose.translation().z() - .29) > .02) return 40;

    // Full resolution also needs separate storage for the latest scan and retained reference.
    atlas::Tracker3D rotating(0, atlas::YawMode::Fixed, atlas::ReferenceMode::Keyframe);
    for (int i = 0; i <= 7; ++i) {
        const auto scan = render(level * cameraPose({0,0,0}, 4*i,0,0), i);
        const auto fit = rotating.update(scan, std::acos(-1.) / 45);
        const auto forward = fit.pose.linear().col(2);
        if (!fit.accepted() || std::abs(std::atan2(forward.x(), forward.z()) -
            i * std::acos(-1.) / 45) > 1e-5 || rotating.referenceSequence() != (i < 4 ? 0 : 4))
            return 41;
        if (rotating.lastScan().points_ != atlas::localCloud(scan).points_) return 42;
    }
    if (!rotating.update(render(level * cameraPose({0,0,0}, 28,0,0), 8)).accepted() ||
        rotating.referenceSequence() != 8) return 43;

    std::ostringstream diagnostics;
    atlas::compareTurn({{5.01, blank}, {5.11, render(start, 1)}}, gyro, rates, diagnostics);
    if (diagnostics.str().find(",0,depth_coverage,depth_coverage,depth_coverage,depth_coverage\n")
        == std::string::npos) return 45;

    // Densify a room image so the reduced scan falls below 40% of the pixels.
    const auto room = render(start, 0);
    DepthFrame dense{0, 256, 192, {160,160,129.5,97.5}, {}};
    for (int y = 0; y < dense.height; ++y)
        for (int x = 0; x < dense.width; ++x)
            dense.meters.push_back(room.meters[(y / 4) * room.width + x / 4]);
    // Retain one pixel in three across the whole room, preserving geometric diversity.
    auto partial = dense;
    for (std::size_t i = 0; i < partial.meters.size(); ++i)
        if (i % 3) partial.meters[i] = 0;
    if (atlas::Tracker3D().update(partial).rejection != "depth_coverage") return 46;
    std::ostringstream lower;
    atlas::compareTurn({{5.01, partial}, {5.11, partial}}, gyro, rates, lower, .30);
    std::istringstream records(lower.str());
    if (!std::getline(records, line) || !std::getline(records, line) ||
        line.substr(line.size() - 4) != ",,,,") return 47;
    atlas::Tracker3D reduced(.10);
    const auto fullSize = atlas::localCloud(dense).points_.size();
    if (!reduced.update(dense).accepted() || reduced.lastScan().points_.size() != fullSize ||
        reduced.trackingPoints() >= .4 * dense.meters.size()) return 12;
    const auto referenceSize = reduced.trackingPoints();
    if (!reduced.update(dense).accepted() || reduced.lastScan().points_.size() != fullSize) return 13;
    auto sparse = dense;
    std::fill(sparse.meters.begin() + 15000, sparse.meters.end(), 0.);
    if (reduced.update(sparse).accepted() || reduced.lastScan().points_.size() != fullSize ||
        reduced.trackingPoints() != referenceSize) return 14;
    if (reduced.update(dense).state != State::Recovered) return 15;
    if (atlas::Tracker3D(100).update(dense).accepted()) return 16;

    atlas::Tracker3D recovery;
    if (recovery.update(blank).state != State::Waiting) return 2;
    auto wall = blank;
    std::fill(wall.meters.begin(), wall.meters.end(), 2.);
    const auto flat = recovery.update(wall);
    if (flat.state != State::Waiting || flat.rejection != "initial_geometry") return 3;
    if (!recovery.update(render(start, 1)).accepted()) return 4;
    const auto trusted = recovery.update(render(start * cameraPose({.03,0,0}, 1,0,0), 2));
    if (!trusted.accepted()) return 5;
    const auto uncertain = recovery.update(blank);
    const auto lost = recovery.update(blank);
    if (uncertain.state != State::Uncertain || lost.state != State::Lost ||
        uncertain.pose.matrix() != trusted.pose.matrix() || lost.pose.matrix() != trusted.pose.matrix())
        return 6;

    // Valid depth at an unrelated distance cannot re-establish tracking.
    std::fill(wall.meters.begin(), wall.meters.end(), 12.);
    if (recovery.update(wall).state != State::Lost) return 7;
    const auto relative = cameraPose({.06,.01,0}, 2,1,-1);
    const auto back = recovery.update(render(start * relative, 6), std::acos(-1.));
    if (back.state != State::Recovered || (back.pose.translation()-relative.translation()).norm() > .02)
        return 8;
    if (recovery.update(render(start * relative, 7)).state != State::Tracking) return 9;

    for (int miss = 1; miss <= 5; ++miss) {
        const auto held = recovery.update(blank);
        if (held.accepted() || (held.state == State::RestartRequired) != (miss == 5)) return 10;
    }
    if (recovery.update(render(start * relative, 13)).state != State::RestartRequired) return 11;
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
