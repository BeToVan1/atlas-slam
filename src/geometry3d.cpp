#include "geometry3d.hpp"
#include "geometry.hpp"
#include <stdexcept>

namespace atlas {
Pose3D cameraPose(Eigen::Vector3d position, double yaw, double pitch, double roll) {
    using Eigen::AngleAxisd;
    using Eigen::Vector3d;
    const double rad = std::acos(-1.0) / 180.0;
    // For column vectors the rightmost rotation acts first. Positive pitch
    // turns forward (+Z) toward up (+Y), hence the negative X angle.
    Pose3D pose = Pose3D::Identity();
    pose.linear() = (AngleAxisd(yaw * rad, Vector3d::UnitY()) *
                     AngleAxisd(-pitch * rad, Vector3d::UnitX()) *
                     AngleAxisd(roll * rad, Vector3d::UnitZ())).toRotationMatrix();
    pose.translation() = position;
    return pose;
}

Cloud localCloud(const DepthFrame& frame) {
    const auto& k = frame.intrinsics;
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.meters.size() != static_cast<std::size_t>(frame.width) * frame.height ||
        !(k.fx > 0 && k.fy > 0) || !std::isfinite(k.fx) || !std::isfinite(k.fy) ||
        !std::isfinite(k.cx) || !std::isfinite(k.cy))
        throw std::invalid_argument("Invalid frame dimensions or camera calibration");

    Cloud cloud;
    cloud.points_.reserve(frame.meters.size());
    for (int row = 0; row < frame.height; ++row) {
        for (int col = 0; col < frame.width; ++col) {
            const double z = frame.meters[static_cast<std::size_t>(row) * frame.width + col];
            if (z <= 0 || !std::isfinite(z)) continue;
            const auto p = makePoint(col, row, z, k);
            cloud.points_.emplace_back(p.x, p.y, p.z);
        }
    }
    return cloud;
}
}
