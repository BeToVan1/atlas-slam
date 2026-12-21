#include "tracker3d.hpp"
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
        if (estimate.assisted) std::cout << "Motion assisted frame " << frame->sequence << '\n';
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
        mixed.add(estimate.pose, relative);
    }
    mixed.report("Six-axis walk", .04, .8);

    DepthFrame blank{0,64,48,{40,40,32,24},std::vector<double>(3072, 0)};
    try { handheld.update(blank); return 2; }
    catch (const std::runtime_error&) {}
    atlas::Tracker3D wall;
    std::fill(blank.meters.begin(), blank.meters.end(), 2.);
    wall.update(blank);
    try { wall.update(blank); return 3; }
    catch (const std::runtime_error&) {}
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
