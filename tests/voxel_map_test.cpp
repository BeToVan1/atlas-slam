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
    try { VoxelMap bad(1, 0, 0); return 3; } catch (const std::invalid_argument&) {}
    VoxelMap confirmed(1, 0, 3);
    Estimate trusted{Pose3D::Identity(), 1, 0};
    Cloud hits;
    auto observe = [&](int count, double x) {
        hits.points_.assign(count, Eigen::Vector3d(x, 0, 0));
        confirmed.integrate(trusted, hits);
    };
    observe(100, .1);
    observe(50, .2);
    observe(1, 2.1); // A different voxel.
    trusted.state = TrackingState::Lost;
    observe(100, .3);
    check(confirmed.size() == 0);
    trusted.state = TrackingState::Recovered;
    observe(25, .4);
    check(confirmed.size() == 1 && confirmed.samples() == 176);
    int visited = 0;
    confirmed.forEachPoint([&](const Eigen::Vector3d& p) {
        ++visited;
        check(std::abs(p.x() - 30.0 / 175) < 1e-9);
    });
    check(visited == 1);
    observe(1, .5);
    check(confirmed.size() == 1);

    // A hit can count only once per accepted frame. Expire stale evidence,
    // keep hits on the inclusive window boundary, and retain confirmed cells.
    try { VoxelMap bad(1, 0, 3, 2); return 4; } catch (const std::invalid_argument&) {}
    try { VoxelMap bad(1, 0, 3, 65); return 5; } catch (const std::invalid_argument&) {}
    VoxelMap recent(1, 0, 3, 5);
    Cloud empty;
    hits.points_.assign(20, Eigen::Vector3d(.1, .1, 1));
    recent.integrate(trusted, hits); // 1
    recent.integrate(trusted, empty);
    recent.integrate(trusted, hits); // 3
    recent.integrate(trusted, empty);
    recent.integrate(trusted, empty);
    recent.integrate(trusted, hits); // 6: frame 1 expired
    check(recent.size() == 0);
    trusted.state = TrackingState::Lost;
    recent.integrate(trusted, hits);
    trusted.state = TrackingState::Tracking;
    recent.integrate(trusted, hits); // 7: frames 3, 6 and 7
    check(recent.size() == 1);
    for (int i = 0; i < 80; ++i) recent.integrate(trusted, empty);
    recent.integrate(trusted, hits);
    check(recent.size() == 1 && recent.samples() == 100);

    VoxelMap longest(1, 0, 2, 64);
    longest.integrate(trusted, hits);
    for (int i = 0; i < 63; ++i) longest.integrate(trusted, empty);
    longest.integrate(trusted, hits); // 64-frame gap invalidates the earlier hit.
    check(longest.size() == 0);
    for (int i = 0; i < 62; ++i) longest.integrate(trusted, empty);
    longest.integrate(trusted, hits);
    check(longest.size() == 1);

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
