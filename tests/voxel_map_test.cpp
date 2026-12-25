#include "voxel_map.hpp"
#include <open3d/io/PointCloudIO.h>
#include <filesystem>
#include <iostream>
#include <stdexcept>

void check(bool ok) {
    if (!ok) throw std::runtime_error("Voxel map check failed");
}

int main() try {
    using namespace atlas;
    try { VoxelMap bad(0); return 1; } catch (const std::invalid_argument&) {}
    try { VoxelMap bad(1, -1); return 2; } catch (const std::invalid_argument&) {}
    VoxelMap limited(.05, 5);
    Estimate moved{Pose3D::Identity(), 1, 0};
    moved.pose.translation().z() = 8;
    Cloud depths;
    depths.points_ = {{1, 0, 5}, {0, 0, 5.01}};
    limited.integrate(moved, depths);
    check(limited.samples() == 1 && limited.size() == 1);
    limited.forEachPoint([](const Eigen::Vector3d& p) { check(p.z() == 13); });
    VoxelMap map(1);
    Estimate pose{Pose3D::Identity(), 1, 0};
    Cloud scan;
    scan.points_ = {{0.1, 0, 0}, {0.2, 0, 0}};
    map.integrate(pose, scan);
    pose.pose.translation().x() = 1;
    scan.points_ = {{-0.4, 0, 0}, {-1.01, 0, 0}};
    map.integrate(pose, scan);
    check(map.size() == 2 && map.samples() == 4);
    pose.state = TrackingState::Lost;
    map.integrate(pose, scan);
    check(map.samples() == 4);

    const auto file = "voxel_test.ply";
    map.save(file);
    Cloud loaded;
    check(open3d::io::ReadPointCloud(file, loaded) && loaded.points_.size() == 2);
    check(loaded.GetMinBound().isApprox(Eigen::Vector3d(-0.01, 0, 0)));
    check(loaded.GetMaxBound().isApprox(Eigen::Vector3d(0.3, 0, 0)));
    try { map.save(file); return 1; } catch (const std::runtime_error&) {}
    std::filesystem::remove(file);
    try { VoxelMap(1).save(file); return 1; } catch (const std::runtime_error&) {}

    const auto bytes = map.memory().current;
    pose.state = TrackingState::Recovered;
    for (int i = 0; i < 10000; ++i) map.integrate(pose, scan);
    check(map.samples() == 20004 && map.size() == 2);
    check(bytes > 0 && map.memory().current == bytes);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
