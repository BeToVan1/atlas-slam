#pragma once
#include "geometry.hpp"
#include "geometry3d.hpp"
#include <cmath>
#include <vector>

namespace atlas {
// All frames in a clip share the same calibration. Render the current
// measurements on the reference camera's grid, leaving unseen pixels at 0.
inline std::vector<double> reprojectDepth(const DepthFrame& frame, const Pose3D& toReference) {
    const auto& k = frame.intrinsics;
    std::vector<double> depth(frame.meters.size(), 0.);
    for (int row = 0; row < frame.height; ++row) {
        for (int col = 0; col < frame.width; ++col) {
            const double z = frame.meters[row * frame.width + col];
            if (z <= 0) continue;
            const auto p = makePoint(col, row, z, k);
            const Eigen::Vector3d q = toReference * Eigen::Vector3d(p.x, p.y, p.z);
            if (q.z() <= 0 || !q.allFinite()) continue;

            // Invert makePoint in the reference camera. Image rows increase down.
            const double u = std::floor(k.cx + k.fx * q.x() / q.z() + .5);
            const double v = std::floor(k.cy - k.fy * q.y() / q.z() + .5);
            if (!(u >= 0 && u < frame.width && v >= 0 && v < frame.height)) continue;

            // A nearer point hides a farther one at the same pixel (z-buffer).
            auto& visible = depth[static_cast<int>(v) * frame.width + static_cast<int>(u)];
            if (!visible || q.z() < visible) visible = q.z();
        }
    }
    return depth;
}
}
