#pragma once
#include "camera.hpp"
#include <cmath>

struct Point {
    double x, y, z;
};

inline Point makePoint(int column, int row, double depthMeters,
                       Intrinsics k = {400,400,320,240}) {
    const double x = (column - k.cx) * depthMeters / k.fx;
    const double y = (k.cy - row) * depthMeters / k.fy;
    return {x, y, depthMeters};
}

struct Pose {
    double x;
    double yawDegrees;  // Positive turns right, toward world +X.
    double y = 0, z = 0;
};

inline Point rotateYaw(Point local, double degrees) {
    const double radians = degrees * std::acos(-1.0) / 180.0;
    const double c = std::cos(radians);
    const double s = std::sin(radians);
    return {local.x * c + local.z * s,
            local.y,
            -local.x * s + local.z * c};
}

inline Point toWorld(Point local, Pose camera) {
    Point world = rotateYaw(local, camera.yawDegrees);
    world.x += camera.x;
    world.y += camera.y;
    world.z += camera.z;
    return world;
}
