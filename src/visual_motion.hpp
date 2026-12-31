#pragma once
#include "geometry3d.hpp"
#include "rgbd_camera.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <set>

namespace atlas {
// Compare a proposed save directly to the last saved photo, independent of
// accumulated gyro and ICP motion. RoomScan requires identical intrinsics.
inline std::optional<Pose3D> visualMotion(const RgbdFrame& current, const cv::Mat& saved) {
    const auto& depth = current.depth;
    constexpr int minimum = 30;
    if (saved.empty() || saved.size() != current.bgr.size() ||
        saved.size() != cv::Size(depth.width, depth.height) ||
        depth.meters.size() != saved.total() || saved.total() < minimum)
        return std::nullopt;

    auto sift = cv::SIFT::create();
    cv::Mat image, reference, a, b;
    std::vector<cv::KeyPoint> from, to;
    cv::cvtColor(current.bgr, image, cv::COLOR_BGR2GRAY);
    cv::cvtColor(saved, reference, cv::COLOR_BGR2GRAY);
    sift->detectAndCompute(image, cv::noArray(), from, a);
    sift->detectAndCompute(reference, cv::noArray(), to, b);
    if (a.rows < minimum || b.rows < minimum) return std::nullopt;
    std::vector<std::vector<cv::DMatch>> matches;
    cv::BFMatcher().knnMatch(a, b, matches, 2);

    // Use the current depth to lift features into OpenCV camera coordinates.
    const auto& k = depth.intrinsics;
    std::vector<cv::Point3d> points;
    std::vector<cv::Point2d> pixels;
    std::set<int> sources, targets;
    for (const auto& m : matches) {
        if (m.size() < 2 || m[0].distance >= .75 * m[1].distance) continue;
        const auto p = from[m[0].queryIdx].pt, q = to[m[0].trainIdx].pt;
        const cv::Point src(p), dst(q);
        if (!src.inside(cv::Rect(0, 0, depth.width, depth.height))) continue;
        const int i = src.y * depth.width + src.x;
        const double z = depth.meters[i];
        if (!(z >= .25 && z <= 4.)) continue;
        // Multiple SIFT orientations at one pixel still get only one vote.
        if (!sources.insert(i).second || !targets.insert(dst.y * depth.width + dst.x).second) continue;
        points.emplace_back((p.x - k.cx) * z / k.fx, (p.y - k.cy) * z / k.fy, z);
        pixels.emplace_back(q.x, q.y);
    }
    if (points.size() < minimum) return std::nullopt;
    const cv::Matx33d lens(k.fx, 0, k.cx, 0, k.fy, k.cy, 0, 0, 1);
    cv::Vec3d r, t;
    std::vector<int> inliers;
    if (!cv::solvePnPRansac(points, pixels, lens, cv::noArray(), r, t, false, 300, 3.f, .99, inliers)
        || inliers.size() < minimum || inliers.size() < .6 * points.size()) return std::nullopt;
    // Require broad support. A few details on one object are insufficient.
    std::vector<cv::Point2f> support;
    for (int id : inliers) support.emplace_back(pixels[id]);
    const auto area = cv::boundingRect(support);
    if (area.width < .3 * saved.cols || area.height < .3 * saved.rows) return std::nullopt;

    const double angle = cv::norm(r);
    if (!std::isfinite(angle) || !std::isfinite(cv::norm(t))) return std::nullopt;
    Pose3D change = Pose3D::Identity();
    // OpenCV Y points down, ATLAS Y points up. Reflect the translation and
    // convert the axis of rotation (an axial vector) by negating X and Z.
    change.translation() = Eigen::Vector3d(t[0], -t[1], t[2]);
    if (angle > 0)
        change.linear() = Eigen::AngleAxisd(angle, Eigen::Vector3d(-r[0], r[1], -r[2]) / angle).toRotationMatrix();
    return change;
}

// Only override a live save when the evidence is well below both thresholds.
inline std::optional<Pose3D> smallVisualMotion(const RgbdFrame& current, const cv::Mat& saved) {
    const auto change = visualMotion(current, saved);
    if (!change || change->translation().norm() >= .05 ||
        Eigen::AngleAxisd(change->linear()).angle() >= 5 * CV_PI / 180.) return std::nullopt;
    return change;
}
}
