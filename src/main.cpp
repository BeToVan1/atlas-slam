#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>

struct Point {
    double x, y, z;
};

Point makePoint(int column, int row, double depthMeters) {
    constexpr int centerX = 320;
    constexpr int centerY = 240;
    constexpr double focalPixels = 400.0;

    const double x = (column - centerX) * depthMeters / focalPixels;
    const double y = (centerY - row) * depthMeters / focalPixels;
    return {x, y, depthMeters};
}

struct Camera {
    double x;
    double yawDegrees;  // Positive turns right, toward world +X.
};

Point rotateYaw(Point local, double degrees) {
    const double radians = degrees * std::acos(-1.0) / 180.0;
    const double c = std::cos(radians);
    const double s = std::sin(radians);
    return {local.x * c + local.z * s,
            local.y,
            -local.x * s + local.z * c};
}

Point toWorld(Point local, Camera camera) {
    Point world = rotateYaw(local, camera.yawDegrees);
    world.x += camera.x;
    return world;
}

double simulatedDepth(int column, int row, Camera camera) {
    // One unit of camera depth. The camera stays at world Z = 0.
    const Point ray = rotateYaw(makePoint(column, row, 1.0), camera.yawDegrees);
    if (ray.z <= 0.0) return 0.0;  // Facing away from both planes.

    const double panelDepth = 1.5 / ray.z;
    const double hitX = camera.x + ray.x * panelDepth;
    const double hitY = ray.y * panelDepth;
    const bool onPanel = std::abs(hitX) < 0.295 && std::abs(hitY) < 0.22;
    return onPanel ? panelDepth : 2.0 / ray.z;
}

bool saveCloud(const char* path, const std::vector<Point>& cloud) {
    std::ofstream file(path);
    file << "ply\nformat ascii 1.0\nelement vertex " << cloud.size() << '\n'
         << "property double x\nproperty double y\nproperty double z\nend_header\n";
    for (const Point& point : cloud) {
        file << point.x << ' ' << point.y << ' ' << point.z << '\n';
    }
    file.close();
    if (!file) {
        std::cerr << "Could not write " << path << '\n';
        return false;
    }
    std::cout << "Saved " << cloud.size() << " points to " << path << '\n';
    return true;
}

bool scan(const std::vector<Camera>& cameras, const char* rawPath, const char* alignedPath) {
    std::vector<Point> raw, aligned;
    for (Camera camera : cameras) {
        for (int row = 0; row < 480; row += 4) {
            for (int column = 0; column < 640; column += 4) {
                const double depth = simulatedDepth(column, row, camera);
                if (depth == 0.0) continue;
                const Point local = makePoint(column, row, depth);
                raw.push_back(local);
                aligned.push_back(toWorld(local, camera));
            }
        }
    }
    return saveCloud(rawPath, raw) && saveCloud(alignedPath, aligned);
}

int main() {
    const std::vector<Camera> slide = {{-0.6, 0}, {0, 0}, {0.6, 0}};
    const std::vector<Camera> turn = {{0, -20}, {0, 0}, {0, 20}};
    if (!scan(slide, "raw.ply", "aligned.ply")) return 1;
    if (!scan(turn, "turn_raw.ply", "turn_aligned.ply")) return 1;
    return 0;
}
