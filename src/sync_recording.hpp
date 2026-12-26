#pragma once
#include "frame_turn.hpp"
#include <fstream>
#include <sstream>
#include <string>

namespace atlas {
struct SyncRecording {
    std::vector<SensorStamp> depth, gyro;
    std::vector<Rates> rates;
};

inline SyncRecording readSyncRecording(const char* path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open sync recording.");
    std::string line;
    std::getline(input, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "sensor,sequence,device_seconds,x_rad_s,y_rad_s,z_rad_s")
        throw std::runtime_error("Expected an ATLAS sync recording.");

    // USB batches can arrive interleaved. Preserve each sensor's own ordering.
    SyncRecording recording;
    auto& [depth, gyro, rates] = recording;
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

    return recording;
}
}
