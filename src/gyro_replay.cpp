#include "gyro.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("Usage: atlas_gyro gyro_recording.csv");
    std::ifstream input(argv[1]);
    if (!input) throw std::runtime_error("Cannot open gyro recording.");
    std::string line;
    std::getline(input, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "sequence,seconds,x_rad_s,y_rad_s,z_rad_s")
        throw std::runtime_error("Expected an ATLAS gyro CSV.");

    std::vector<atlas::GyroSample> samples;
    long long previous = 0;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        int sequence;
        double t, x, y, z;
        char a, b, c, d;
        if (!(row >> sequence >> a >> t >> b >> x >> c >> y >> d >> z) ||
            a != ',' || b != ',' || c != ',' || d != ',' || !(row >> std::ws).eof())
            throw std::runtime_error("Invalid gyro row " + std::to_string(samples.size() + 2));
        if (!samples.empty() && sequence != previous + 1)
            throw std::runtime_error("Missing or out-of-order gyro sample.");
        previous = sequence;
        samples.push_back({t, y});
    }
    if (input.bad()) throw std::runtime_error("Error reading gyro recording.");

    const auto turn = atlas::estimateLevelTurn(samples);
    const double degrees = 180.0 / std::acos(-1.0);
    std::cout << std::fixed << std::setprecision(4)
              << samples.size() << " samples over " << samples.back().seconds << " s\n"
              << "Sensor Y bias: " << turn.biasRadPerSecond * degrees << " deg/s\n"
              << "Raw turn: " << turn.rawRadians * degrees << " deg\n"
              << "Corrected turn (right positive): " << turn.correctedRadians * degrees << " deg\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
