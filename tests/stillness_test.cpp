#include "stillness.hpp"
#include <stdexcept>

int main() {
    atlas::StillnessWindow window;
    auto check = [&](double x, std::optional<bool> expected, std::optional<double> yaw = 0.,
                     bool accepted = true, double dt = .1) {
        const auto result = window.update({x, 0, 0}, accepted, dt, yaw);
        if (result != expected) throw std::runtime_error("Unexpected stillness classification");
    };
    // Eleven positions give ten intervals. Back-and-forth jitter cancels.
    for (int i = 0; i < 10; ++i) check(i % 2 * .004, std::nullopt);
    check(0, true);
    check(.004, true);
    check(.004, false, -.001);
    for (int i = 1; i < 10; ++i) check(.004 + i * .004, std::nullopt);
    check(.044, false);  // 4 mm per step, but 40 mm net.
    check(.054, false);
    for (int i = 0; i < 9; ++i) check(.054, std::nullopt);
    check(.054, std::nullopt, std::nullopt);
    for (int i = 0; i < 9; ++i) check(.054, std::nullopt);
    check(.054, std::nullopt, 0., true, .2);
    for (int i = 0; i < 9; ++i) check(.054, std::nullopt);
    check(.054, std::nullopt, 0., false);
    for (int i = 0; i < 10; ++i) check(.054, std::nullopt);
    check(.054, true);
}
