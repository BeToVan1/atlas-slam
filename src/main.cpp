#include <algorithm>
#include <random>
#include <map>
#include <tuple>
#include <iomanip>
#include <limits>
#include <string>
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
    double y = 0, z = 0;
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
    world.y += camera.y;
    world.z += camera.z;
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

struct Errors {
    double depthSigma;   // meters
    double xPerStep;     // meters per frame transition
    double yawPerStep;   // degrees per frame transition
};

Camera estimate(Camera truth, int step, Errors errors) {
    truth.x += step * errors.xPerStep;
    truth.yawDegrees += step * errors.yawPerStep;
    return truth;
}

struct Cell {
    Point sum{};
    int count = 0;
};

std::vector<Point> voxelFilter(const std::vector<Point>& points, double side) {
    std::map<std::tuple<int, int, int>, Cell> cells;
    auto index = [side](double value) { return int(std::floor(value / side)); };
    for (Point p : points) {
        Cell& cell = cells[{index(p.x), index(p.y), index(p.z)}];
        cell.sum.x += p.x;
        cell.sum.y += p.y;
        cell.sum.z += p.z;
        ++cell.count;
    }
    std::vector<Point> result;
    for (const auto& [key, cell] : cells) {
        result.push_back({cell.sum.x / cell.count, cell.sum.y / cell.count,
                          cell.sum.z / cell.count});
    }
    return result;
}

bool checkErrors() {
    const Camera start{0, 0};
    const Errors errors{.02, .01, .2};
    const Camera end = estimate(start, 35, errors);
    const auto cells = voxelFilter({{-.01,0,0},{.01,0,0},{.03,0,0}}, .1);
    return start.x == 0 && estimate(start, 0, errors).x == 0 &&
           std::abs(end.x - .35) < 1e-9 && end.yawDegrees == 7 &&
           cells.size() == 2 && std::abs(cells[1].x - .02) < 1e-9;
}

bool walkRoom() {
    const Errors errors{.02, .01, .2};
    std::mt19937 rng(42);
    std::normal_distribution<double> gaussian(0.0, 1.0);
    std::vector<Point> distorted;
    std::ofstream samples("depth.csv");
    samples << std::setprecision(10);
    std::ofstream poses("poses.csv");
    poses << std::setprecision(12);
    std::vector<Point> map;
    for (int i = 0; i < 36; ++i) {
        const double angle = i * 10.0 * std::acos(-1.0) / 180.0;
        const double x = 2.1 * std::sin(angle), z = -1.25 * std::cos(angle);
        const double yaw = std::atan2(-x, -z) * 180.0 / std::acos(-1.0);
        const Camera camera{x, yaw, 1.35, z};
        const Camera estimated = estimate(camera, i, errors);
        poses << x << ',' << camera.y << ',' << z << ',' << yaw << '\n';
        for (int row = 0; row < 480; row += 10) {
            for (int col = 0; col < 640; col += 10) {
                const Point ray = rotateYaw(makePoint(col, row, 1), yaw);
                const double depth = nearestDepth({x, camera.y, z}, ray);
                if (!std::isfinite(depth)) return false;
                map.push_back(toWorld(makePoint(col, row, depth), camera));
                const double noise = gaussian(rng);
                samples << depth << ',' << noise << '\n';
                const double measured = depth + errors.depthSigma * noise;
                distorted.push_back(toWorld(makePoint(col, row, measured), estimated));
            }
        }
    }
    poses.close();
    samples.close();
    return poses.good() && samples.good() && saveCloud("room.ply", map) &&
           saveCloud("distorted.ply", distorted) &&
           saveCloud("filtered.ply", voxelFilter(distorted, .10));
}

bool checkRoom() {
    // Same direction, different positions: cabinet blocks the wall only on the right.
    const Point forward{0, 0, 1};
    const Point right = rotateYaw(forward, 90);
    const Point world = toWorld(forward, {1, 90, 1.35, -1});
    return nearestDepth({2, 1.35, 0}, forward) == 1.85 &&
           nearestDepth({0, 1.35, 0}, forward) == 2.5 &&
           nearestDepth({1, 1.35, 0}, right) == 2 &&
           nearestDepth({0, 1.35, 0}, {0, -1, 0}) == 1.35 - .85 &&
           world.x == 2 && world.y == 1.35 && std::abs(world.z + 1) < 1e-9;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--check-room") return checkRoom() ? 0 : 1;
    if (argc == 2 && std::string(argv[1]) == "--check-errors") return checkErrors() ? 0 : 1;
    if (!walkRoom()) return 1;
    const std::vector<Camera> slide = {{-0.6, 0}, {0, 0}, {0.6, 0}};
    const std::vector<Camera> turn = {{0, -20}, {0, 0}, {0, 20}};
    if (!scan(slide, "raw.ply", "aligned.ply")) return 1;
    if (!scan(turn, "turn_raw.ply", "turn_aligned.ply")) return 1;
    return 0;
}
