#include "recording.hpp"
#include "simulated_camera.hpp"
#include <filesystem>
#include <iostream>
#include <stdexcept>

void require(bool ok) {
    if (!ok) throw std::runtime_error("Unexpected playback result");
}

template<class Error, class Operation>
void rejects(Operation op) {
    try { op(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Invalid operation was accepted");
}

int main() try {
    namespace fs = std::filesystem;
    const std::string path = "test-roundtrip.atlas";
    SimulatedCamera sim;
    sim.start();
    require(recordFrames(sim, path, 100) == 36);
    rejects<std::runtime_error>([&] { recordFrames(sim, path, 1); });
    sim.stop();
    sim.start();
    PlaybackCamera replay(path);
    rejects<std::logic_error>([&] { replay.capture(); });
    replay.start();
    rejects<std::logic_error>([&] { replay.start(); });
    while (auto expected = sim.capture()) {
        auto actual = replay.capture();
        require(actual && actual->sequence == expected->sequence &&
                actual->width == expected->width && actual->height == expected->height &&
                actual->meters == expected->meters);
        const auto& a = actual->intrinsics;
        const auto& b = expected->intrinsics;
        require(a.fx == b.fx && a.fy == b.fy && a.cx == b.cx && a.cy == b.cy);
    }
    require(!replay.capture() && !replay.capture());
    replay.stop();
    replay.stop();
    rejects<std::logic_error>([&] { replay.capture(); });
    replay.start();
    require(replay.capture().value().sequence == 0);
    replay.stop();

    // Remove only the end marker, then truncate the final image too.
    for (auto bytes : {1, 8}) {
        fs::resize_file(path, fs::file_size(path) - bytes);
        replay.start();
        rejects<std::runtime_error>([&] { while (replay.capture()) {} });
        replay.stop();
    }
    fs::resize_file(path, 2);
    rejects<std::runtime_error>([&] { replay.start(); });
    fs::remove(path);
    sim.stop();
    sim.start();
    require(recordFrames(sim, path, 2) == 2);
    replay.start();
    require(replay.capture() && replay.capture() && !replay.capture());
    replay.stop();
    fs::remove(path);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
