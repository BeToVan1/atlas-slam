#include "sync_recording.hpp"
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) try {
    const bool turns = argc == 3 && std::string(argv[2]) == "--turns";
    if (argc != 2 && !turns)
        throw std::invalid_argument("Usage: atlas_interpolate sync_recording.csv [--turns]");
    const auto [depth, gyro, rates] = atlas::readSyncRecording(argv[1]);

    if (turns) {
        const double bias = atlas::stationaryBiasY(gyro, rates);
        std::cerr << "Assuming first 5 s stationary. Y bias: " << bias << " rad/s\n";
        std::cout << "from_frame,to_frame,dt_s,raw_yaw_rad,corrected_yaw_rad\n" << std::setprecision(15);
        std::size_t right = 0, valid = 0;
        for (std::size_t i = 1; i < depth.size(); ++i) {
            const auto& a = depth[i - 1];
            const auto& b = depth[i];
            const double dt = b.seconds - a.seconds;
            const auto raw = atlas::levelTurnRadians(gyro, rates, a.seconds, b.seconds, right);
            std::cout << a.sequence << ',' << b.sequence << ',' << dt << ',';
            if (raw) {
                // We already negated sensor Y, so subtracting its bias adds bias * dt.
                std::cout << *raw << ',' << *raw + bias * dt;
                ++valid;
            } else std::cout << ',';
            std::cout << '\n';
        }
        std::cerr << valid << '/' << depth.size() - 1 << " intervals have yaw estimates.\n";
        return valid ? 0 : 1;
    }

    std::cout << "frame,device_seconds,gyro_left,gyro_right,alpha,x_rad_s,y_rad_s,z_rad_s\n"
              << std::setprecision(15);
    std::size_t right = 0, covered = 0;
    for (const auto& frame : depth) {
        const auto pair = atlas::findBracket(gyro, frame.seconds, right);
        std::cout << frame.sequence << ',' << frame.seconds;
        if (!pair) {
            std::cout << ",,,,,,\n";  // Missing data is different from zero angular velocity.
            continue;
        }
        const auto [a, b, alpha] = *pair;
        std::cout << ',' << gyro[a].sequence << ',' << gyro[b].sequence << ',' << alpha;
        for (std::size_t axis = 0; axis < 3; ++axis)
            std::cout << ',' << atlas::interpolateRate(rates[a][axis], rates[b][axis], alpha);
        std::cout << '\n';
        ++covered;
    }
    std::cerr << covered << '/' << depth.size() << " depth frames have gyro rates.\n";
    return covered ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
