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

int main() {
    std::vector<Point> cloud;
    for (int row = 0; row < 480; row += 4) {
        for (int column = 0; column < 640; column += 4) {
            cloud.push_back(makePoint(column, row, 2.0));
        }
    }

    std::ofstream file("wall.ply");
    file << "ply\nformat ascii 1.0\nelement vertex " << cloud.size() << '\n'
         << "property double x\nproperty double y\nproperty double z\nend_header\n";
    for (const Point& point : cloud) {
        file << point.x << ' ' << point.y << ' ' << point.z << '\n';
    }
    file.close();
    if (!file) {
        std::cerr << "Could not write wall.ply\n";
        return 1;
    }
    std::cout << "Saved " << cloud.size() << " points to wall.ply\n";
    return 0;
}
