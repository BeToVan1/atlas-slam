#pragma once
#include "camera.hpp"
#include <algorithm>
#include <cmath>

// Call once after starting a depth source. Leave subsequent frames untouched.
struct WarmupResult {
    int consumed;
    bool ready;
};

inline WarmupResult warmUpDepth(Camera& source) {
    constexpr int discard = 12; // Coverage can pass before the startup depth shift.
    constexpr int required = 3;
    constexpr int limit = 30;
    constexpr double minimumCoverage = 0.40; // Same coverage floor as Tracker3D.
    int streak = 0;
    for (int count = 1; count <= limit; ++count) {
        auto frame = source.capture();
        if (!frame) return {count - 1, false};
        // Count received frames, since device sequence numbers can skip.
        if (count <= discard) continue;
        const auto& depths = frame->meters;
        const auto valid = std::count_if(depths.begin(), depths.end(),
            [](double z) { return z > 0 && std::isfinite(z); });
        if (!depths.empty() && valid >= minimumCoverage * depths.size())
            ++streak;
        else
            streak = 0;
        if (streak == required) return {count, true};
    }
    return {limit, false};
}
