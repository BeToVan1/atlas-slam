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

// The camera moves sideways without rotating. All distances are in meters.
Point toWorld(Point local, double cameraX) {
    return {local.x + cameraX, local.y, local.z};
}

double simulatedDepth(int column, int row, double cameraX) {
    // Test where this pixel's ray crosses the plane of a 59 x 44 cm panel.
    const Point hit = toWorld(makePoint(column, row, 1.5), cameraX);
    const bool onPanel = std::abs(hit.x) < 0.295 && std::abs(hit.y) < 0.22;
    return onPanel ? 1.5 : 2.0;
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

int main() {
    std::vector<Point> raw, aligned;
    for (double cameraX : {-0.6, 0.0, 0.6}) {
        for (int row = 0; row < 480; row += 4) {
            for (int column = 0; column < 640; column += 4) {
                const double depth = simulatedDepth(column, row, cameraX);
                const Point local = makePoint(column, row, depth);
                raw.push_back(local);
                aligned.push_back(toWorld(local, cameraX));
            }
        }
    }
    if (!saveCloud("raw.ply", raw) || !saveCloud("aligned.ply", aligned)) {
        return 1;
    }
    return 0;
}
