#pragma once

#include "geometry3d.hpp"
#include <open3d/geometry/TriangleMesh.h>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace atlas {
// A turn in place lets every frame share one ray origin. Each direction
// stores a distance to the visible surface, like a depth panorama.
struct PivotView {
    Eigen::Matrix3d worldToCamera;
    std::vector<std::uint16_t> mm;
};

inline float medianRange(const std::vector<PivotView>& views, int w, int h,
                         const Intrinsics& k, const Eigen::Vector3d& ray,
                         std::vector<float>& samples) {
    samples.clear();
    for (const auto& view : views) {
        const Eigen::Vector3d q = view.worldToCamera * ray;
        if (q.z() <= 0) continue;
        const double u = k.cx + k.fx*q.x()/q.z() + .5;
        const double v = k.cy - k.fy*q.y()/q.z() + .5;
        if (!(u >= 0 && u < w && v >= 0 && v < h)) continue;
        const int mm = view.mm[int(v)*w + int(u)];
        // Convert forward depth to distance along the unit ray before voting.
        if (mm >= 250 && mm <= 4000) samples.push_back(float(.001*mm / q.z()));
    }
    if (samples.size() < 3) return 0;
    auto mid = samples.begin() + samples.size()/2;
    std::nth_element(samples.begin(), mid, samples.end());
    const float median = samples.size()%2 ? *mid : (*mid + *std::max_element(samples.begin(), mid)) / 2;
    const auto votes = std::count_if(samples.begin(), samples.end(), [median](float value) {
        return std::abs(value - median) <= .04f + .015f*median*median;
    });
    return votes >= 3 && 4*static_cast<std::size_t>(votes) >= samples.size() ? median : 0;
}

inline std::shared_ptr<open3d::geometry::TriangleMesh> panoramaMesh(
        const std::vector<PivotView>& views, int w, int h, const Intrinsics& k) {
    constexpr int width = 1440, height = 720;  // One sample per quarter degree.
    const double step = 2 * std::acos(-1.) / width;
    std::vector<Eigen::Vector3d> rays(width*height);
    cv::Mat1f ranges(height, width);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int y = 0; y < height; ++y) {
        const double pitch = (height/2 - y - .5)*step;
        std::vector<float> samples;
        samples.reserve(views.size());
        for (int x = 0; x < width; ++x) {
            const double yaw = (x - width/2)*step;
            auto& ray = rays[y*width+x];
            ray = {std::sin(yaw)*std::cos(pitch), std::sin(pitch), std::cos(yaw)*std::cos(pitch)};
            ranges(y,x) = medianRange(views, w, h, k, ray, samples);
        }
    }
    // Wrap the seam. The 5x5 median can repair small gaps only where at
    // least 13 neighbors have depth. Larger empty regions stay empty.
    constexpr int pad = 14;
    cv::Mat1f padded, smooth;
    cv::copyMakeBorder(ranges, padded, 0, 0, pad, pad, cv::BORDER_WRAP);
    cv::medianBlur(padded, padded, 5);
    cv::bilateralFilter(padded, smooth, 15, .10, 5);
    cv::bilateralFilter(smooth, padded, 11, .08, 4);

    auto mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    std::vector<int> ids(width*height, -1);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float distance = padded(y,x+pad);
            if (distance < .25f) continue;
            const int i = y*width+x;
            ranges(y,x) = distance;
            ids[i] = static_cast<int>(mesh->vertices_.size());
            Eigen::Vector3d point = rays[i]*distance;
            point.z() *= -1;  // OBJ forward is -Z.
            mesh->vertices_.push_back(point);
        }
    }
    // Connect adjacent rays only within one surface. Split each quad along
    // the smaller range jump, as in the fixed-camera surface mesh.
    const auto distance = [&](int i) { return ranges(i/width,i%width); };
    const auto edge = [&](int a, int b) {
        return ids[a]<0 || ids[b]<0 ? 1e6f : std::abs(distance(a)-distance(b));
    };
    const auto face = [&](int a, int b, int c) {
        if (ids[a]<0 || ids[b]<0 || ids[c]<0) return;
        const float nearest = std::min({distance(a), distance(b), distance(c)});
        if (std::max({edge(a,b), edge(b,c), edge(c,a)}) < .06f + .05f*nearest)
            mesh->triangles_.emplace_back(ids[a],ids[b],ids[c]);
    };
    for (int y = 0; y < height-1; ++y) {
        for (int x = 0; x < width; ++x) {
            const int a = y*width+x, b = y*width+(x+1)%width, c = a+width, d = b+width;
            if (edge(a,d) < edge(b,c)) {
                face(a,c,d); face(a,d,b);
            } else {
                face(a,c,b); face(c,d,b);
            }
        }
    }
    return mesh;
}
}
