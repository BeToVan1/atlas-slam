#pragma once
#include "geometry3d.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace atlas {
// Local binary format. Each complete record contains a row-major camera-to-world
// transform and its depth image. No footer needed when the viewer disconnects.
class RoomScan {
public:
    explicit RoomScan(const std::filesystem::path& path, bool simulated = false) {
        if (path.extension() != ".room" || std::filesystem::exists(path))
            throw std::invalid_argument("Choose a new .room file");
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(path, std::ios::binary);
        out.write(simulated ? "ATS1" : "ATR1", 4);
    }

    int savedViews() const noexcept { return count; }

    // Keep measuring every turn in PivotTracker. Only the disk writes are
    // spaced out. A steady 360-degree sweep needs at most 3 + 514 views.
    bool samplePivot(const DepthFrame& frame, const Pose3D& pose) {
        constexpr double spacingDegrees = 0.7;
        const double spacing = spacingDegrees * std::acos(-1.) / 180.;
        // Compare rotations directly so crossing +/-180 degrees is continuous.
        const Eigen::AngleAxisd delta(anchor.linear().transpose() * pose.linear());
        if (count >= 3 && delta.angle() < spacing) return true;
        anchor = pose;
        return add(frame, pose);
    }

    // Multiple observations help fill stereo dropouts. Limit the number of
    // near-identical views so a long pause cannot dominate the reconstruction.
    bool sample(const DepthFrame& frame, const Pose3D& pose) {
        if (count >= 10 && ++gap < 2) return true;
        const Pose3D step = anchor.inverse() * pose;
        if (!count || step.translation().norm() >= .02 || Eigen::AngleAxisd(step.linear()).angle() >= .025) {
            anchor = pose;
            repeats = 0;
        }
        if (repeats >= 10) return true;
        ++repeats;
        gap = 0;
        return add(frame, pose);
    }

    bool add(const DepthFrame& frame, const Pose3D& pose) {
        if (!count) {
            width = frame.width;
            height = frame.height;
            k = frame.intrinsics;
            write(std::int32_t(width));
            write(std::int32_t(height));
            write(k.fx); write(k.fy); write(k.cx); write(k.cy);
        }
        const auto& lens = frame.intrinsics;
        if (width != frame.width || height != frame.height || lens.fx != k.fx ||
            lens.fy != k.fy || lens.cx != k.cx || lens.cy != k.cy ||
            frame.meters.size() != std::size_t(width) * height)
            throw std::runtime_error("Room scan calibration changed");
        write(frame.sequence);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c) write(pose.matrix()(r,c));
        mm.resize(frame.meters.size());
        for (std::size_t i = 0; i < mm.size(); ++i) {
            const double z = frame.meters[i];
            mm[i] = z >= .25 && z <= 4.0 ? static_cast<std::uint16_t>(z * 1000 + .5) : 0;
        }
        out.write(reinterpret_cast<const char*>(mm.data()), mm.size() * sizeof(mm[0]));
        out.flush();
        return ++count < 600;
    }

private:
    template<class T> void write(T value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    }
    std::ofstream out;
    int count = 0, gap = 0, repeats = 0, width = 0, height = 0;
    Intrinsics k{};
    Pose3D anchor = Pose3D::Identity();
    std::vector<std::uint16_t> mm;
};
}
