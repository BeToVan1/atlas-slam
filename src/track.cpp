#include "tracker3d.hpp"
#include "recording.hpp"
#include "simulated_camera.hpp"
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include <cstdio>
#include <string>
#include <vector>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>

// Local binary stream. Write fields explicitly to avoid struct padding and
// Eigen's column-major layout. Rejected frames carry only the held pose and state.
void sendFrame(std::uint64_t sequence, const atlas::Estimate& result, const atlas::Cloud& scan) {
    const std::uint32_t count = result.accepted() ? static_cast<std::uint32_t>(scan.points_.size()) : 0;
    std::cout.write("ATV2", 4);
    std::cout.write(reinterpret_cast<const char*>(&sequence), sizeof(sequence));
    std::cout.write(reinterpret_cast<const char*>(&count), sizeof(count));
    std::cout.put(static_cast<char>(result.state));

    std::vector<double> data;
    data.reserve(12 + 3 * count);
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 4; ++col)
            data.push_back(result.pose.matrix()(row, col));
    for (std::uint32_t i = 0; i < count; ++i) {
        const Eigen::Vector3d world = result.pose * scan.points_[i];
        data.insert(data.end(), world.data(), world.data() + 3);
    }
    std::cout.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(double));
    std::cout.flush();
}

int main(int argc, char** argv) try {
    const bool viewer = argc > 1 && std::string(argv[1]) == "--viewer";
    const int file = viewer ? 2 : 1;
    if (argc > file + 1) throw std::invalid_argument("Usage: atlas_track [--viewer] [recording.atlas]");
#ifdef _WIN32
    if (viewer && _setmode(_fileno(stdout), _O_BINARY) == -1)
        throw std::runtime_error("Cannot open binary output");
#endif
    std::unique_ptr<Camera> camera;
    if (argc > file) camera = std::make_unique<PlaybackCamera>(argv[file]);
    else camera = std::make_unique<SimulatedCamera>();

    atlas::Tracker3D tracker;
    camera->start();
    if (!viewer) std::cout << std::setprecision(12) << "frame,x,y,z,qx,qy,qz,qw,overlap,rmse_m,assisted,state\n";
    int count = 0;
    bool anchored = false;
    while (auto frame = camera->capture()) {
        const auto result = tracker.update(*frame);
        if (viewer) {
            sendFrame(frame->sequence, result, tracker.lastScan());
            if (!std::cout) break;
            ++count;
            continue;
        }
        const auto& t = result.pose.translation();
        const Eigen::Quaterniond q(result.pose.linear());
        std::cout << frame->sequence << ',' << t.x() << ',' << t.y() << ',' << t.z()
                  << ',' << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w();
        if (!anchored || !result.accepted()) std::cout << ",,";
        else std::cout << ',' << result.overlap << ',' << result.rmse;
        anchored = anchored || result.accepted();
        std::cout << ',' << (result.state == atlas::TrackingState::Assisted)
                  << ',' << static_cast<int>(result.state) << '\n';
        ++count;
    }
    camera->stop();
    if (!count) throw std::runtime_error("No frames in recording");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
