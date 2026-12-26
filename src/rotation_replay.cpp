#include "rotation3d.hpp"
#include "gyro_calibration.hpp"
#include "sync_recording.hpp"
#include <iomanip>
#include <iostream>
#include <string>

int replayFrames(const atlas::SyncRecording& log, std::size_t stride) {
    const auto bias = atlas::gyroBias(log.gyro, log.rates);
    std::cout << "from_frame,to_frame,dt_s,atlas_qw,atlas_qx,atlas_qy,atlas_qz\n"
              << std::setprecision(17);
    std::size_t total = 0, valid = 0;
    // Match the comparison recorder's every-third-frame selection when requested.
    for (std::size_t i = 2 * stride - 1; i < log.depth.size(); i += stride) {
        const auto& a = log.depth[i - stride];
        const auto& b = log.depth[i];
        const auto turn = atlas::rotationBetween(log.gyro, log.rates, bias, a.seconds, b.seconds);
        ++total;
        std::cout << a.sequence << ',' << b.sequence << ',' << b.seconds - a.seconds;
        if (turn) {
            const auto q = atlas::oakRotationToAtlas(turn->orientation);
            std::cout << ',' << q.w() << ',' << q.x() << ',' << q.y() << ',' << q.z();
            ++valid;
        } else {
            std::cout << ",,,,";  // Missing data must remain distinct from zero rotation.
        }
        std::cout << '\n';
    }
    std::cerr << valid << '/' << total << " intervals have 3D rotations. First 5 s assumed stationary.\n";
    return valid ? 0 : 1;
}

int main(int argc, char** argv) try {
    const bool frames = argc == 3 && std::string(argv[2]) == "--frames";
    const bool everyThird = argc == 3 && std::string(argv[2]) == "--every-third";
    const bool check = argc == 3 && std::string(argv[2]) == "--calibration";
    if (argc != 2 && !frames && !everyThird && !check)
        throw std::invalid_argument("Usage: atlas_rotation sync_recording.csv [--frames | --every-third | --calibration]");
    const auto log = atlas::readSyncRecording(argv[1]);
    const auto calibration = atlas::checkCalibration(log.gyro, log.rates);
    if (check) {
        std::cout << calibration << '\n';
        return calibration.passed() ? 0 : 2;
    }
    if (!calibration.passed()) std::cerr << "Warning: " << calibration << '\n';
    if (frames || everyThird) return replayFrames(log, everyThird ? 3 : 1);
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
