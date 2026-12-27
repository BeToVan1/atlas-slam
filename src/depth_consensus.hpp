#pragma once
#include "geometry3d.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <vector>

namespace atlas {
// An 8x8 patch every four pixels. Patch centers are 1.5, 5.5, ... on
// the original pixel grid, so the principal point needs a half-pixel correction.
inline Intrinsics reducedLens(Intrinsics k) {
    return {k.fx/4, k.fy/4, (k.cx-1.5)/4, (k.cy-1.5)/4};
}

struct DepthView {
    Pose3D pose;
    std::vector<float> meters;
};

inline std::vector<float> patchDepth(const std::vector<std::uint16_t>& mm, int w, int h) {
    std::vector<float> depth((w/4)*(h/4));
    for (int y = 0; y < h/4; ++y) {
        for (int x = 0; x < w/4; ++x) {
            int samples[64], n = 0;
            for (int v = std::max(0,4*y-2); v < std::min(h,4*y+6); ++v) {
                for (int u = std::max(0,4*x-2); u < std::min(w,4*x+6); ++u) {
                    const int d = mm[v*w+u];
                    if (d >= 250 && d <= 4000) samples[n++] = d;
                }
            }
            if (n < 12) continue;
            std::nth_element(samples, samples+n/2, samples+n);
            const int median = samples[n/2];
            // Heuristic in mm. Stereo depth uncertainty increases with range.
            const int tolerance = 25 + median*median/50000;
            int sum = 0, support = 0;
            for (int j = 0; j < n; ++j) {
                if (std::abs(samples[j]-median) <= tolerance) {
                    sum += samples[j];
                    ++support;
                }
            }
            // Mixed surfaces at an edge may have no clear majority.
            if (support >= 10 && support*5 >= n*3)
                depth[y*(w/4)+x] = sum / (1000.f*support);
        }
    }
    return depth;
}

// Compare a patch with the same location in 3D, even as the camera moves.
// Each neighbor votes at most once. Never feed a filtered result back in.
inline void confirmDepth(const std::deque<DepthView>& views, int index,
                         int w, int h, Intrinsics k, float* output) {
    const auto& current = views[index];
    struct Neighbor {
        Pose3D transform;
        const float* depth;
    };
    std::vector<Neighbor> neighbors;
    for (const auto& view : views) {
        if (&view != &current)
            neighbors.push_back({view.pose.inverse()*current.pose, view.meters.data()});
    }
    std::fill_n(output, w*h, 0.f);
    for (int v = 0; v < h; ++v) {
        for (int u = 0; u < w; ++u) {
            const float d = current.meters[v*w+u];
            if (!d) continue;
            const Eigen::Vector3d ray((u-k.cx)/k.fx, (k.cy-v)/k.fy, 1.);
            double sum = d;
            int agree = 0, valid = 0;
            for (const auto& [transform, depth] : neighbors) {
                const Eigen::Vector3d q = transform*(ray*d);
                if (q.z() < .25 || q.z() > 4.) continue;
                const double x = std::floor(k.fx*q.x()/q.z()+k.cx+.5);
                const double y = std::floor(k.cy-k.fy*q.y()/q.z()+.5);
                if (!(x >= 0 && x < w && y >= 0 && y < h)) continue;
                const float measured = depth[int(y)*w+int(x)];
                if (!measured) continue;
                ++valid;
                if (std::abs(q.z()-measured) > .04+.015*d*d) continue;
                // Solve measured = (R*ray).z * depth + t.z on the current ray.
                const double slope = transform.linear().row(2).dot(ray);
                if (slope < .5) continue;
                const double estimate = (measured-transform.translation().z()) / slope;
                if (!(estimate >= .25 && estimate <= 4.)) continue;
                sum += estimate;
                ++agree;
            }
            if (agree >= 2 && agree*3 >= valid)
                output[v*w+u] = static_cast<float>(sum/(1+agree));
        }
    }
}
}
