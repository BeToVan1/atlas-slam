#include "sensor_timing.hpp"
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("Usage: atlas_interpolate sync_recording.csv");
    std::ifstream input(argv[1]);
    if (!input) throw std::runtime_error("Cannot open sync recording.");
    std::string line;
    std::getline(input, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "sensor,sequence,device_seconds,x_rad_s,y_rad_s,z_rad_s")
        throw std::runtime_error("Expected an ATLAS sync recording.");

    // USB batches can arrive interleaved. Preserve each sensor's own ordering.
    std::vector<atlas::SensorStamp> depth, gyro;
    std::vector<std::array<double, 3>> rates;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        std::string sensor;
        atlas::SensorStamp stamp;
        if (!std::getline(row, sensor, ',') || !(row >> stamp.sequence) ||
            row.get() != ',' || !(row >> stamp.seconds) || row.get() != ',')
            throw std::runtime_error("Invalid sensor timestamp row.");
        if (sensor == "depth") {
            if (row.get() != ',' || row.get() != ',')
                throw std::runtime_error("Invalid depth row.");
            depth.push_back(stamp);
        } else if (sensor == "gyro") {
            double x, y, z;
            if (!(row >> x) || row.get() != ',' || !(row >> y) || row.get() != ',' ||
                !(row >> z) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                throw std::runtime_error("Invalid gyro rates.");
            gyro.push_back(stamp);
            rates.push_back({x, y, z});
        } else throw std::runtime_error("Unknown sensor.");
        if (!(row >> std::ws).eof()) throw std::runtime_error("Unexpected sensor columns.");
    }
    if (input.bad()) throw std::runtime_error("Cannot read sync recording.");
    atlas::measureStream(depth);
    atlas::measureStream(gyro);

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
