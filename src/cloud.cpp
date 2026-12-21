#include "geometry3d.hpp"
#include "recording.hpp"
#include "simulated_camera.hpp"
#include <iostream>
#include <memory>
#include <stdexcept>

int main(int argc, char** argv) try {
    if (argc > 2) throw std::invalid_argument("Usage: atlas_cloud [recording.atlas]");
    std::unique_ptr<Camera> camera;
    if (argc == 2) camera = std::make_unique<PlaybackCamera>(argv[1]);
    else camera = std::make_unique<SimulatedCamera>();
    camera->start();
    const auto frame = camera->capture();
    camera->stop();
    if (!frame) throw std::runtime_error("Empty recording");
    auto cloud = atlas::localCloud(*frame);
    if (cloud.IsEmpty()) throw std::runtime_error("Frame has no valid depth");

    // A known example pose for demonstrating the transform, not a tracking result.
    const auto pose = atlas::cameraPose({5, 3, 2}, 90, 0, 0);
    const Eigen::Vector3d local(0, 0, 4);
    const Eigen::Vector3d world = pose * local;
    std::cout << "Example pose: (5, 3, 2) m, yaw +90 degrees\n"
              << "Local point: " << local.transpose() << "\nWorld point: " << world.transpose()
              << "\nBack to local: " << (pose.inverse() * world).transpose() << '\n';
    cloud.Transform(pose.matrix());
    const auto filtered = cloud.VoxelDownSample(0.10);
    std::cout << "Frame " << frame->sequence << ": " << cloud.points_.size()
              << " valid points, " << filtered->points_.size() << " after 10 cm voxel filtering\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
