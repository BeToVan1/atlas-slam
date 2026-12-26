#include "rotation3d.hpp"
#include "sync_recording.hpp"
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("Usage: atlas_rotation sync_recording.csv");
    const auto log = atlas::readSyncRecording(argv[1]);
    const auto result = atlas::integrateRotation(log.gyro, log.rates);
    const Eigen::AngleAxisd net(result.orientation);
    // Axis times angle gives signed components of one equivalent rotation.
    // These are in the starting sensor frame, not camera Euler angles.
    const Eigen::Vector3d rotationVector = net.axis() * net.angle();
    const Eigen::Quaterniond camera = atlas::oakRotationToAtlas(result.orientation);
    const Eigen::AngleAxisd mapped(camera);
    const Eigen::Vector3d cameraVector = mapped.axis() * mapped.angle();
    const double degrees = 180 / std::acos(-1.);
    std::cout << std::fixed << std::setprecision(4)
              << "Assuming first 5 s stationary. Integrated seconds: "
              << log.gyro.back().seconds - log.gyro.front().seconds - 5 << '\n'
              << "Y-only level turn (right positive), deg: " << result.levelTurn * degrees << '\n'
              << "Net 3D angle (0 to 180, not yaw), deg: " << net.angle() * degrees << '\n'
              << "Sensor rotation vector (X Y Z), deg: " << (rotationVector * degrees).transpose() << '\n'
              << "ATLAS rotation vector (X Y Z), deg: " << (cameraVector * degrees).transpose() << '\n'
              << "Sensor quaternion (w x y z): " << result.orientation.w() << ' '
              << result.orientation.vec().transpose() << '\n';
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
