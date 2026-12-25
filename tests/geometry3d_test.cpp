#include "geometry3d.hpp"
#include "geometry.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>

using Eigen::Vector3d;
using atlas::cameraPose;

void check(Vector3d actual, Vector3d expected) {
    if ((actual - expected).norm() > 1e-10 || !actual.allFinite())
        throw std::runtime_error("Unexpected transformed coordinates");
}

int main() try {
    const auto zero = Vector3d::Zero();
    check(cameraPose(zero, 0, 90, 0) * Vector3d(2,0,5), {2,5,0});
    check(cameraPose(zero, 0, 0, 90) * Vector3d(5,0,0), {0,5,0});
    check(cameraPose({5,3,2}, 90, 0, 0) * Vector3d(0,0,4), {9,3,2});
    const auto mixed = cameraPose({2,3,4}, 90, 90, 90);
    check(mixed * Vector3d(1,2,3), {1,6,6});
    const Vector3d local(1.3, -.4, 2.5);
    const auto pose = cameraPose({-1,2,3}, 37, -20, 15);
    check(pose.inverse() * (pose * local), local);
    const auto old = toWorld({1.3,-.4,2.5}, {-1,37,2,3});
    check(cameraPose({-1,2,3},37,0,0) * local, {old.x,old.y,old.z});

    // Replace yaw without changing the translation, pitch, roll or original step.
    const double rad = std::acos(-1.0) / 180.0;
    const auto predicted = cameraPose({.1, -.02, .03}, 3, -2, 1);
    for (double yaw : {5., -5., 0.}) {
        const auto guess = atlas::gyroInitialGuess(predicted, yaw * rad);
        const auto expected = cameraPose({.1, -.02, .03}, yaw, -2, 1);
        if (!guess.matrix().isApprox(expected.matrix(), 1e-10))
            throw std::runtime_error("Incorrect gyro initial guess");
    }
    const auto wrapped = atlas::gyroInitialGuess(cameraPose(zero, 179, 0, 0), -179 * rad);
    check(wrapped * local, cameraPose(zero, -179, 0, 0) * local);
    check(atlas::gyroInitialGuess(predicted, std::nullopt) * local, predicted * local);
    check(atlas::gyroInitialGuess(predicted, std::numeric_limits<double>::quiet_NaN()) * local,
          predicted * local);
    check(atlas::gyroInitialGuess(mixed, 0.) * local, mixed * local);

    atlas::Cloud table;
    table.points_.emplace_back(2,3,4);
    table.normals_.emplace_back(0,1,0);
    table.Transform(cameraPose({10,0,0},0,0,0).matrix());
    check(table.points_[0], {12,3,4});
    check(table.normals_[0], {0,1,0});
    table.Transform(cameraPose(zero,0,0,180).matrix());
    check(table.normals_[0], {0,-1,0});

    const auto cloud = atlas::localCloud({0,3,2,{100,100,1,1},{2,0,2,0,0,0}});
    if (cloud.points_.size() != 2 || cloud.VoxelDownSample(.10)->points_.size() != 1)
        throw std::runtime_error("Unexpected valid point or voxel count");
    check(cloud.points_[0], {-.02,.02,2});
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
