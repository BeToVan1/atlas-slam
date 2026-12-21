#pragma once
#include "camera.hpp"
#include <Eigen/Geometry>
#include <open3d/geometry/PointCloud.h>

namespace atlas {
using Pose3D = Eigen::Isometry3d;
using Cloud = open3d::geometry::PointCloud;

// Local to world. X right, Y up, Z forward. Angles in degrees.
Pose3D cameraPose(Eigen::Vector3d position, double yaw, double pitch, double roll);
Cloud localCloud(const DepthFrame& frame);
}
