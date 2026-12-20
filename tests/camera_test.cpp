#include "simulated_camera.hpp"
#include <iostream>
#include <memory>
#include <stdexcept>

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Operation>
void mustReject(Operation operation) {
    try { operation(); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("Invalid camera operation accepted");
}

int main() try {
    std::unique_ptr<Camera> camera = std::make_unique<SimulatedCamera>();
    mustReject([&] { camera->capture(); });
    camera->start();
    mustReject([&] { camera->start(); });
    auto first = camera->capture();
    require(first && first->sequence == 0, "Wrong first frame");
    require(first->width == 64 && first->height == 48 && first->meters.size() == 3072,
            "Unexpected frame shape");
    require(first->meters.at(24*64+32) == 3.75, "Wrong center depth");
    const auto ray = makePoint(42, 14, 2, first->intrinsics);
    require(ray.x == .5 && ray.y == .5, "Incorrect calibration");
    for (int i = 1; i < 36; ++i) {
        auto frame = camera->capture();
        require(frame && frame->sequence == i, "Missing or reordered frame");
    }
    require(!camera->capture() && !camera->capture(), "Expected end of stream");
    camera->stop();
    camera->stop();
    mustReject([&] { camera->capture(); });
    camera->start();
    auto restart = camera->capture();
    require(restart && restart->sequence == 0, "Restart failed");
    camera.reset();
    require(first->meters == restart->meters, "Frame lifetime or replay mismatch");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
