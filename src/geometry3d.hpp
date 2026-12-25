#pragma once
#include "camera.hpp"
#include <Eigen/Geometry>
#include <optional>
#include <open3d/geometry/PointCloud.h>

namespace atlas {
using Pose3D = Eigen::Isometry3d;
using Cloud = open3d::geometry::PointCloud;

// Local to world. X right, Y up, Z forward. Angles in degrees.
Pose3D cameraPose(Eigen::Vector3d position, double yaw, double pitch, double roll);
// Relative ICP guess for a near-level camera. Gyro yaw is right-positive for this interval only.
Pose3D gyroInitialGuess(const Pose3D& predictedStep, std::optional<double> gyroYawRadians);
Cloud localCloud(const DepthFrame& frame);
}
