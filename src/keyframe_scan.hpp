#pragma once
#include "rgbd_camera.hpp"
#include "room_scan.hpp"
#include "tracker3d.hpp"
#include "visual_motion.hpp"
#include <opencv2/imgcodecs.hpp>
#include <cmath>
#include <string>

namespace atlas {
inline constexpr double minimumKeyframeCoverage = .30;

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
                       double coverage) {
    // Assisted tracking borrows motion from an earlier frame along a weak axis.
    if (current.state != TrackingState::Tracking && current.state != TrackingState::Recovered)
        return false;
    if (!(coverage >= minimumKeyframeCoverage)) return false;
    if (!lastSaved) return true;
    const Pose3D change = lastSaved->inverse() * current.pose;
    const double radians = Eigen::AngleAxisd(change.linear()).angle();
    constexpr double epsilon = 1e-12;  // Include values rounded just below the boundary.
    return change.translation().norm() + epsilon >= .15 ||
           radians + epsilon >= 10. * std::acos(-1.) / 180.;
}

class KeyframeScan {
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
    explicit KeyframeScan(const std::filesystem::path& path)
        : folder(createFolder(path)), room(folder / "depth.room") {
        index.exceptions(std::ios::failbit | std::ios::badbit);
        index.open(folder / "frames.csv");
        index << "room_index,depth_sequence,depth_us,color_us,color_file\n";
    }

    int count() const { return room.savedViews(); }
    bool full() const { return !spaceLeft; }

    void consider(const RgbdFrame& pair, const Estimate& current, double coverage) {
        auto candidate = current;
        candidate.pose = trackerToRoom * current.pose;
        if (full() || !shouldSave(lastSaved, candidate, coverage)) return;
        const int id = count();
        const auto name = "color_" + std::to_string(id) + ".png";
        if (pair.bgr.type() != CV_8UC3 || pair.bgr.size() != cv::Size(pair.depth.width, pair.depth.height))
            throw std::invalid_argument("Expected aligned color and depth.");
        if (lastSaved) {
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
        lastPhoto = pair.bgr.clone();
    }
};
}
