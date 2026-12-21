#include "tracker3d.hpp"
#include "recording.hpp"
#include "simulated_camera.hpp"
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>

int main(int argc, char** argv) try {
    if (argc > 2) throw std::invalid_argument("Usage: atlas_track [recording.atlas]");
    std::unique_ptr<Camera> camera;
    if (argc == 2) camera = std::make_unique<PlaybackCamera>(argv[1]);
    else camera = std::make_unique<SimulatedCamera>();

    atlas::Tracker3D tracker;
    camera->start();
    std::cout << std::setprecision(12) << "frame,x,y,z,qx,qy,qz,qw,overlap,rmse_m,assisted\n";
    int count = 0;
    while (auto frame = camera->capture()) {
        const auto result = tracker.update(*frame);
        const auto& t = result.pose.translation();
        const Eigen::Quaterniond q(result.pose.linear());
        std::cout << frame->sequence << ',' << t.x() << ',' << t.y() << ',' << t.z()
                  << ',' << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w();
        if (count == 0) std::cout << ",,"; // No pairwise fit for the origin.
        else std::cout << ',' << result.overlap << ',' << result.rmse;
        std::cout << ',' << result.assisted << '\n';
        ++count;
    }
    camera->stop();
    if (!count) throw std::runtime_error("No frames in recording");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
