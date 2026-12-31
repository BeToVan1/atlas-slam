#pragma once
#include "rgbd_camera.hpp"
#include "pivot_tracker.hpp"
#include "room_scan.hpp"
#include "tracker3d.hpp"
#include "visual_motion.hpp"
#include <opencv2/imgcodecs.hpp>
#include <cmath>
#include <string>

namespace atlas {
inline constexpr double minimumKeyframeCoverage = .30;
enum class ScanMode { Freehand, LeftChair };
// The chair has a known path, so we can save partial views without fitting ICP.
inline constexpr double chairCoverage = .15;

class ChairSweep {
    PivotTracker pivot;
    bool anchored = false;
    double previousYaw = 0, sweep = 0;
public:
    Estimate update(const DepthFrame& frame, const std::optional<Eigen::Quaterniond>& turn,
                    double coverage) {
        if (!anchored && !(coverage >= chairCoverage))
            return {Pose3D::Identity(), 0, 0, TrackingState::Waiting, "depth_coverage"};
        // Once anchored, even blank frames carry part of the turn.
        auto result = pivot.update(frame, turn);
        if (result.accepted()) anchored = true;
        const auto rotation = result.pose.linear();
        // Camera position relative to the chair center, in the starting axes.
        // Subtract its initial position so the first camera is the world origin.
        const Eigen::Vector3d arm(-.30, 0, 0);
        result.pose.translation() = rotation * arm - arm;
        const double yaw = std::atan2(rotation(0,2), rotation(2,2));
        sweep += std::remainder(yaw - previousYaw, 2 * std::acos(-1.));
        previousYaw = yaw;
        return result;
    }

    int degrees() const { return int(std::lround(std::abs(sweep) * 180 / std::acos(-1.))); }
};

// Track the same depth range that RoomScan can store.
inline double limitRoomDepth(DepthFrame& frame) {
    std::size_t valid = 0;
    for (double& z : frame.meters) {
        if (z >= .25 && z <= 4.) ++valid;
        else z = 0;
    }
    return frame.meters.empty() ? 0 : double(valid) / frame.meters.size();
}

inline bool shouldSave(const std::optional<Pose3D>& lastSaved, const Estimate& current,
                       double coverage, ScanMode mode = ScanMode::Freehand) {
    // Assisted tracking borrows motion from an earlier frame along a weak axis.
    if (current.state != TrackingState::Tracking && current.state != TrackingState::Recovered)
        return false;
    if (!(coverage >= (mode == ScanMode::LeftChair ? chairCoverage : minimumKeyframeCoverage)))
        return false;
    if (!lastSaved) return true;
    const Pose3D change = lastSaved->inverse() * current.pose;
    const double radians = Eigen::AngleAxisd(change.linear()).angle();
    constexpr double epsilon = 1e-12;  // Include values rounded just below the boundary.
    return change.translation().norm() + epsilon >= .15 ||
           radians + epsilon >= 10. * std::acos(-1.) / 180.;
}

class KeyframeScan {
    ScanMode mode;
    std::filesystem::path folder;
    RoomScan room;
    std::ofstream index;
    std::optional<Pose3D> lastSaved;
    cv::Mat lastPhoto;
    Pose3D trackerToRoom = Pose3D::Identity();
    bool spaceLeft = true;

    static std::filesystem::path createFolder(const std::filesystem::path& path) {
        if (!std::filesystem::create_directories(path))
            throw std::runtime_error("Choose a new recording directory.");
        return path;
    }

public:
    explicit KeyframeScan(const std::filesystem::path& path, ScanMode mode = ScanMode::Freehand)
        : mode(mode), folder(createFolder(path)), room(folder / "depth.room") {
        index.exceptions(std::ios::failbit | std::ios::badbit);
        index.open(folder / "frames.csv");
        index << "room_index,depth_sequence,depth_us,color_us,color_file\n";
    }

    int count() const { return room.savedViews(); }
    bool full() const { return !spaceLeft; }

    void consider(const RgbdFrame& pair, const Estimate& current, double coverage) {
        auto candidate = current;
        candidate.pose = trackerToRoom * current.pose;
        if (full() || !shouldSave(lastSaved, candidate, coverage, mode)) return;
        const int id = count();
        const auto name = "color_" + std::to_string(id) + ".png";
        if (pair.bgr.type() != CV_8UC3 || pair.bgr.size() != cv::Size(pair.depth.width, pair.depth.height))
            throw std::invalid_argument("Expected aligned color and depth.");
        if (mode == ScanMode::Freehand && lastSaved) {
            if (auto visual = smallVisualMotion(pair, lastPhoto)) {
                // Retain the measured small movement. Future tracker increments
                // start here instead of carrying this false displacement forward.
                trackerToRoom = *lastSaved * *visual * current.pose.inverse();
                return;
            }
        }
        if (!cv::imwrite((folder / name).string(), pair.bgr))
            throw std::runtime_error("Failed to save keyframe color.");
        // Publish a row only after both the photo and its pose/depth record exist.
        spaceLeft = room.add(pair.depth, candidate.pose);
        index << id << ',' << pair.depth.sequence << ',' << pair.depthUs << ','
              << pair.colorUs << ',' << name << '\n' << std::flush;
        lastSaved = candidate.pose;
        if (mode == ScanMode::Freehand) lastPhoto = pair.bgr.clone();
    }
};
}
