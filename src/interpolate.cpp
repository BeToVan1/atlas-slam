#include "frame_turn.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) try {
    const bool turns = argc == 3 && std::string(argv[2]) == "--turns";
    if (argc != 2 && !turns)
        throw std::invalid_argument("Usage: atlas_interpolate sync_recording.csv [--turns]");
    std::ifstream input(argv[1]);
    if (!input) throw std::runtime_error("Cannot open sync recording.");
    std::string line;
    std::getline(input, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "sensor,sequence,device_seconds,x_rad_s,y_rad_s,z_rad_s")
        throw std::runtime_error("Expected an ATLAS sync recording.");

    // USB batches can arrive interleaved. Preserve each sensor's own ordering.
    std::vector<atlas::SensorStamp> depth, gyro;
    std::vector<atlas::Rates> rates;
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

    if (turns) {
        // This replay mode requires the first five seconds to be stationary.
        const double cutoff = gyro.front().seconds + 5;
        double bias = 0;
        std::size_t count = 0;
        while (count < gyro.size() && gyro[count].seconds < cutoff) {
            if (count && gyro[count].seconds - gyro[count - 1].seconds > atlas::maxGyroGap)
                throw std::runtime_error("Gap during gyro calibration.");
            bias += rates[count][1];
            ++count;
        }
        if (count == gyro.size() || cutoff - gyro[count - 1].seconds > atlas::maxGyroGap)
            throw std::runtime_error("Need five seconds of stationary calibration.");
        bias /= count;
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
