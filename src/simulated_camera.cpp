#include "simulated_camera.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

struct Box {
    Point low, high;
};

constexpr double miss = std::numeric_limits<double>::infinity();

// Restrict the ray to the interval between two parallel faces.
bool clip(double origin, double direction, double low, double high,
          double& enter, double& leave) {
    if (std::abs(direction) < 1e-10) return low <= origin && origin <= high;
    double a = (low - origin) / direction;
    double b = (high - origin) / direction;
    if (a > b) std::swap(a, b);
    enter = std::max(enter, a);
    leave = std::min(leave, b);
    return enter <= leave;
}

double hitDepth(Point eye, Point ray, Box box) {
    double enter = -miss, leave = miss;
    if (!clip(eye.x, ray.x, box.low.x, box.high.x, enter, leave) ||
        !clip(eye.y, ray.y, box.low.y, box.high.y, enter, leave) ||
        !clip(eye.z, ray.z, box.low.z, box.high.z, enter, leave)) return miss;
    if (leave <= 0) return miss;
    return enter > 0 ? enter : leave;  // Inside the room we see the exit face.
}

const std::vector<Box> room = {
    {{-3, 0, -2.5}, {3, 2.8, 2.5}},          // Room shell
    {{1.25, 0, 1.85}, {2.65, 2.1, 2.45}},    // Cabinet
    {{-2.8, .70, 1.6}, {-1, .8, 2.35}},      // Desk
    {{-2.8, 0, 1.6}, {-2.7, .7, 2.35}},
    {{-1.1, 0, 1.6}, {-1, .7, 2.35}},
    {{-2.3, .8, 2}, {-1.5, 1.35, 2.1}},      // Monitor
    {{-.85, .75, -.5}, {.85, .85, .5}},       // Table
    {{-.8, 0, -.45}, {-.7, .75, -.35}},
    {{.7, 0, -.45}, {.8, .75, -.35}},
    {{-.8, 0, .35}, {-.7, .75, .45}},
    {{.7, 0, .35}, {.8, .75, .45}}
};

double nearestDepth(Point eye, Point ray) {
    double depth = miss;
    for (const Box& box : room) depth = std::min(depth, hitDepth(eye, ray, box));
    return depth;
}

Pose roomPose(int step) {
    const double angle = step * 10.0 * std::acos(-1.0) / 180.0;
    const double x = 2.1 * std::sin(angle), z = -1.25 * std::cos(angle);
    const double yaw = std::atan2(-x, -z) * 180.0 / std::acos(-1.0);
    return {x, yaw, 1.35, z};
}

void SimulatedCamera::start() {
    if (running) throw std::logic_error("Camera already running");
    next = 0;
    running = true;
}

void SimulatedCamera::stop() noexcept {
    running = false;
}

std::optional<DepthFrame> SimulatedCamera::capture() {
    if (!running) throw std::logic_error("Camera is stopped");
    if (next == 36) return std::nullopt;

    const Pose pose = roomPose(next);
    // Original 640x480 grid sampled every tenth pixel, starting at (0, 0).
    DepthFrame frame{static_cast<std::uint64_t>(next), 64, 48, {40,40,32,24}, {}};
    frame.meters.reserve(frame.width * frame.height);
    for (int row = 0; row < frame.height; ++row) {
        for (int col = 0; col < frame.width; ++col) {
            const Point local = makePoint(col, row, 1, frame.intrinsics);
            const Point ray = rotateYaw(local, pose.yawDegrees);
            const double depth = nearestDepth({pose.x, pose.y, pose.z}, ray);
            if (!std::isfinite(depth)) throw std::runtime_error("Ray missed room");
            frame.meters.push_back(depth);
        }
    }
    ++next;
    return frame;
}
