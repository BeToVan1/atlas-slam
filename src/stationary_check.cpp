#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "stationary_check.hpp"
#include "geometry.hpp"
#include "recording.hpp"
#include "room_scan.hpp"
#include "tracker3d.hpp"
#include <open3d/t/geometry/RaycastingScene.h>
#include <open3d/t/geometry/TriangleMesh.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace atlas {
StationaryCheck prepareStationaryCheck(const std::string& clip, const std::filesystem::path& folder) {
    PlaybackCamera camera(clip);
    camera.start();
    StationaryCheck trial;
    Tracker3D tracker(.03, YawMode::InitialGuess, ReferenceMode::Keyframe);
    std::vector<Pose3D> poses;
    double peakMeters = 0, peakRadians = 0;
    int count = 0;
    int width = 0, height = 0;
    Intrinsics lens{};
    std::uint64_t previous = 0;
    while (auto frame = camera.capture()) {
        if (++count > 120 || count * frame->meters.size() > 16000000)
            throw std::runtime_error("Use a short stationary clip");
        const auto& k = frame->intrinsics;
        if (count == 1) {
            width = frame->width;
            height = frame->height;
            lens = k;
        } else if (width != frame->width || height != frame->height ||
                   lens.fx != k.fx || lens.fy != k.fy || lens.cx != k.cx || lens.cy != k.cy ||
                   frame->sequence <= previous) {
            throw std::runtime_error("Camera calibration changed or frames out of order");
        }
        previous = frame->sequence;
        // Separate the test frames before tracking, even for the motion prediction.
        if (count % 5 == 0) {
            trial.heldOut.push_back(std::move(*frame));
            continue;
        }
        const auto estimate = tracker.update(*frame);
        if (!estimate.accepted()) continue;  // Both meshes use the same accepted frames.
        poses.push_back(estimate.pose);
        peakMeters = std::max(peakMeters, estimate.pose.translation().norm());
        peakRadians = std::max(peakRadians, Eigen::AngleAxisd(estimate.pose.linear()).angle());
        trial.training.push_back(std::move(*frame));
    }
    camera.stop();
    if (trial.training.size() < 3 || trial.heldOut.empty())
        throw std::runtime_error("Need three tracked frames and at least one held-out frame");
    if (!std::filesystem::create_directory(folder))
        throw std::runtime_error("Choose a new output folder");
    RoomScan fixed(folder/"fixed.room"), tracked(folder/"icp.room");
    for (std::size_t i = 0; i < poses.size(); ++i) {
        fixed.add(trial.training[i], Pose3D::Identity());
        tracked.add(trial.training[i], poses[i]);
    }
    std::cout << "Used " << poses.size() << "/" << count - trial.heldOut.size()
              << " training frames, held out " << trial.heldOut.size()
              << ". Peak ICP displacement: " << peakMeters * 100 << " cm, "
              << peakRadians * 180 / std::acos(-1.) << " degrees\n";
    return trial;
}

static bool inRange(double z) { return z >= .25 && z <= 4.; }

// Missing predictions count against agreement. A missing sensor sample
// cannot be used to judge either mesh. Each valid sample gets one vote.
static void score(const std::string& name, const std::vector<DepthFrame>& heldOut,
                  const float* predicted) {
    std::size_t valid = 0, covered = 0, matched = 0;
    for (const auto& frame : heldOut) {
        for (std::size_t i = 0; i < frame.meters.size(); ++i) {
            const double z = frame.meters[i];
            if (!inRange(z)) continue;
            ++valid;
            if (!std::isfinite(predicted[i]) || predicted[i] <= 0) continue;
            ++covered;
            if (std::abs(predicted[i]-z) <= .10) ++matched;
        }
    }
    if (!valid) throw std::runtime_error("No valid held-out depth");
    std::cout << name << ": samples=" << valid << " coverage=" << 100.*covered/valid
              << "% within_10cm=" << 100.*matched/valid << "%\n";
}

void StationaryCheck::scoreMedian() const {
    std::vector<float> median(training.front().meters.size(), 0.f);
    std::vector<double> samples;
    for (std::size_t i = 0; i < median.size(); ++i) {
        samples.clear();
        for (const auto& f : training)
            if (inRange(f.meters[i])) samples.push_back(f.meters[i]);
        if (samples.empty()) continue;
        std::sort(samples.begin(), samples.end());
        const auto n = samples.size();
        median[i] = static_cast<float>((samples[(n-1)/2] + samples[n/2]) * .5);
    }
    score("median", heldOut, median.data());
}

void StationaryCheck::scoreMesh(const std::string& name, const open3d::geometry::TriangleMesh& mesh) const {
    namespace geometry = open3d::t::geometry;
    geometry::RaycastingScene scene;
    scene.AddTriangles(geometry::TriangleMesh::FromLegacy(mesh));
    // A stationary camera always sees the scene from the anchor pose. Rays
    // with Z = -1 in OBJ coordinates make t_hit the forward depth in meters.
    const auto& frame = training.front();
    open3d::core::Tensor rays({frame.height, frame.width, 6}, open3d::core::Float32);
    auto* ray = rays.GetDataPtr<float>();
    for (int y = 0; y < frame.height; ++y) {
        for (int x = 0; x < frame.width; ++x) {
            const auto p = makePoint(x, y, 1., frame.intrinsics);
            ray[0] = ray[1] = ray[2] = 0;
            ray[3] = static_cast<float>(p.x);
            ray[4] = static_cast<float>(p.y);
            ray[5] = -1;
            ray += 6;
        }
    }
    const auto depth = scene.CastRays(rays).at("t_hit");
    score(name, heldOut, depth.GetDataPtr<float>());
}
}
