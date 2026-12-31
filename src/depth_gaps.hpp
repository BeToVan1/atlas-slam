#pragma once
#include <cmath>
#include <vector>

namespace atlas {
// Estimate short missing runs only between similar depths. Both passes read
// the same input so an estimate can never become an endpoint for another gap.
inline void fillSmallGaps(float* result, int width, int height) {
    constexpr int maxGap = 6;
    constexpr float tolerance = .03f;
    const std::vector<float> depth(result, result + width * height);
    auto scan = [&](int start, int stride, int length) {
        int left = -1;
        for (int right = 0; right < length; ++right) {
            const float b = depth[start + right * stride];
            if (!b) continue;
            const int span = right - left;
            if (left >= 0 && span > 1 && span <= maxGap + 1) {
                const float a = depth[start + left * stride];
                if (std::abs(a - b) <= tolerance) {
                    for (int step = 1; step < span; ++step) {
                        const float estimate = a + (b - a) * step / span;
                        float& value = result[start + (left + step) * stride];
                        if (!value) value = estimate;
                        else if (std::abs(value - estimate) <= tolerance)
                            value = (value + estimate) / 2;
                        else value = 0; // Horizontal and vertical estimates disagree.
                    }
                }
            }
            left = right;
        }
    };
    for (int y = 0; y < height; ++y) scan(y * width, 1, width);
    for (int x = 0; x < width; ++x) scan(x, width, height);
}
}
