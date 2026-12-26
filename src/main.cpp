#include "capture_stream.hpp"
#include "recording.hpp"
#include "simulated_camera.hpp"
#ifdef ATLAS_WITH_DEPTHAI
#include "oak_camera.hpp"
#endif
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include <cstdio>
#include <memory>
#include <stdexcept>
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

double simulatedDepth(int column, int row, Pose camera) {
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

bool scan(const std::vector<Pose>& cameras, const char* rawPath, const char* alignedPath) {
    std::vector<Point> raw, aligned;
    for (Pose camera : cameras) {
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

struct Errors {
    double depthSigma;   // meters
    double xPerStep;     // meters per frame transition
    double yawPerStep;   // degrees per frame transition
};

Pose estimate(Pose truth, int step, Errors errors) {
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
    const Pose start{0, 0};
    const Errors errors{.02, .01, .2};
    const Pose end = estimate(start, 35, errors);
    const auto cells = voxelFilter({{-.01,0,0},{.01,0,0},{.03,0,0}}, .1);
    return start.x == 0 && estimate(start, 0, errors).x == 0 &&
           std::abs(end.x - .35) < 1e-9 && end.yawDegrees == 7 &&
           cells.size() == 2 && std::abs(cells[1].x - .02) < 1e-9;
}

bool walkRoom(Camera& source) {
    const Errors errors{.02, .01, .2};
    std::mt19937 rng(42);
    std::normal_distribution<double> gaussian(0.0, 1.0);
    std::vector<Point> distorted;
    std::ofstream samples("depth.csv");
    samples << std::setprecision(10);
    std::ofstream poses("poses.csv");
    poses << std::setprecision(12);
    std::vector<Point> map;
    while (auto frame = source.capture()) {
        // This export uses known poses for the simulator's benchmark only.
        const int step = static_cast<int>(frame->sequence);
        const Pose camera = roomPose(step);
        const Pose estimated = estimate(camera, step, errors);
        poses << camera.x << ',' << camera.y << ',' << camera.z << ',' << camera.yawDegrees << '\n';
        for (int row = 0; row < frame->height; ++row) {
            for (int col = 0; col < frame->width; ++col) {
                const double depth = frame->meters[row * frame->width + col];
                map.push_back(toWorld(makePoint(col, row, depth, frame->intrinsics), camera));
                const double noise = gaussian(rng);
                samples << depth << ',' << noise << '\n';
                const double measured = depth + errors.depthSigma * noise;
                distorted.push_back(toWorld(makePoint(col, row, measured, frame->intrinsics), estimated));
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

// The preview needs only the camera contract, with no room or trajectory data.
void preview(Camera& source, int limit = std::numeric_limits<int>::max()) {
    for (int i = 0; i < limit; ++i) {
        auto frame = source.capture();
        if (!frame) break;
        const int center = (frame->height/2) * frame->width + frame->width/2;
        std::cout << "Frame " << frame->sequence << " | " << frame->width << 'x'
                  << frame->height << " | center depth ";
        const double meters = frame->meters.at(center);
        if (meters == 0) std::cout << "invalid\n";
        else std::cout << meters << " m\n";
    }
}

// Local pipe format: native uint64 sequence, then 3072 XYZ triples of doubles.
void streamPoints(Camera& source, bool binary) {
    static_assert(sizeof(double) == 8);
#ifdef _WIN32
    if (binary && _setmode(_fileno(stdout), _O_BINARY) == -1)
        throw std::runtime_error("Cannot switch point output to binary mode");
#endif
    std::vector<double> xyz;
    if (binary) xyz.reserve(64 * 48 * 3);
    CaptureStream stream(source);
    std::cout << std::setprecision(17);
    while (auto frame = stream.next()) {
        if (frame->width != 64 || frame->height != 48)
            throw std::runtime_error("Tracking requires 64 x 48 recordings.");
        xyz.clear();
        if (!binary) std::cout << frame->sequence;
        for (int row = 0; row < frame->height; ++row) {
            for (int col = 0; col < frame->width; ++col) {
                const double depth = frame->meters[row * frame->width + col];
                // Preserve missing samples in the grid for the tracker to mask.
                if (depth == 0 && !binary) throw std::runtime_error("Text output requires valid depth.");
                const Point p = makePoint(col, row, depth, frame->intrinsics);
                if (binary) {
                    xyz.push_back(p.x);
                    xyz.push_back(p.y);
                    xyz.push_back(p.z);
                } else {
                    std::cout << ' ' << p.x << ' ' << p.y << ' ' << p.z;
                }
            }
        }
        if (binary) {
            std::cout.write(reinterpret_cast<const char*>(&frame->sequence), sizeof(frame->sequence));
            std::cout.write(reinterpret_cast<const char*>(xyz.data()), xyz.size() * sizeof(double));
            std::cout.flush();
        } else {
            std::cout << std::endl;
        }
        if (!std::cout) break;
    }
}

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--check-room") return checkRoom() ? 0 : 1;
    if (argc == 2 && std::string(argv[1]) == "--check-errors") return checkErrors() ? 0 : 1;
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "--points" || mode == "--points-binary") {
        if (argc > 3) throw std::runtime_error("Usage: atlas " + mode + " [FILE]");
        std::unique_ptr<Camera> source;
        if (argc == 3) source = std::make_unique<PlaybackCamera>(argv[2]);
        else source = std::make_unique<SimulatedCamera>();
        streamPoints(*source, mode == "--points-binary");
        return 0;
    }
    if (mode == "--record" || mode == "--play" || mode == "--oak-record") {
        if (mode != "--oak-record" && argc != 3) {
            throw std::runtime_error("Usage: atlas " + mode + " FILE");
        }
        if (mode == "--play") {
            PlaybackCamera playback(argv[2]);
            playback.start();
            preview(playback);
            return 0;
        }
#ifdef ATLAS_WITH_DEPTHAI
        OakCaptureStats oakStats;
#endif
        std::unique_ptr<Camera> source;
        if (mode == "--oak-record") {
#ifdef ATLAS_WITH_DEPTHAI
            const char* usage = "Usage: atlas --oak-record FILE [--subpixel off|3] [--decimation 1|2] [--filters off|median|speckle|median-speckle|spatial|temporal]";
            if (argc < 3 || argc % 2 == 0 || std::string(argv[2]).rfind("--", 0) == 0)
                throw std::invalid_argument(usage);
            OakOptions options;
            options.stats = &oakStats;
            bool haveSubpixel = false, haveDecimation = false;
            for (int i = 3; i < argc; i += 2) {
                const std::string flag = argv[i], value = argv[i + 1];
                if (flag == "--subpixel" && !haveSubpixel && (value == "off" || value == "3")) {
                    options.subpixel = value == "off" ? SubpixelMode::Off : SubpixelMode::ThreeBits;
                    haveSubpixel = true;
                } else if (flag == "--decimation" && !haveDecimation && (value == "1" || value == "2")) {
                    options.decimation = value == "1" ? 1 : 2;
                    haveDecimation = true;
                } else if (flag == "--filters" && options.filters == FilterMode::Preset) {
                    if (value == "off") options.filters = FilterMode::Off;
                    else if (value == "median") options.filters = FilterMode::Median;
                    else if (value == "speckle") options.filters = FilterMode::Speckle;
                    else if (value == "median-speckle") options.filters = FilterMode::MedianSpeckle;
                    else if (value == "spatial") options.filters = FilterMode::Spatial;
                    else if (value == "temporal") options.filters = FilterMode::Temporal;
                    else throw std::invalid_argument(usage);
                } else {
                    throw std::invalid_argument(usage);
                }
            }
            source = makeOakCamera(options);
#else
            throw std::runtime_error("Rebuild with -DATLAS_WITH_DEPTHAI=ON for OAK recording.");
#endif
        } else {
            source = std::make_unique<SimulatedCamera>();
        }
        source->start();
        const auto limit = mode == "--oak-record" ? 30 : std::numeric_limits<std::size_t>::max();
        RecordingStats stats;
        const auto count = recordFrames(*source, argv[2], limit, &stats);
        source->stop();
        if (mode == "--oak-record" && count && stats.elapsedMs > 0) {
            std::cout << std::fixed << std::setprecision(2)
                      << "Recording FPS=" << 1000.0 * count / stats.elapsedMs
                      << " missing=" << stats.missing << " non_increasing=" << stats.nonIncreasing
                      << "\nMean ms/frame: capture (wait + conversion)=" << stats.captureMs / count
                      << " validation=" << stats.validationMs / count
                      << " write=" << stats.writeMs / count << '\n';
#ifdef ATLAS_WITH_DEPTHAI
            std::cout << "Mean ms/frame: queue_wait=" << oakStats.waitMs / count
                      << " conversion=" << oakStats.conversionMs / count << '\n';
#endif
        }
        std::cout << "Recorded " << count << " frames to " << argv[2] << '\n';
        return 0;
    }
    if (argc == 2 && mode == "--oak-preview") {
#ifdef ATLAS_WITH_DEPTHAI
        auto oak = makeOakCamera();
        oak->start();
        preview(*oak, 30);
        oak->stop();
        return 0;
#else
        throw std::runtime_error("Rebuild with -DATLAS_WITH_DEPTHAI=ON for OAK preview.");
#endif
    }
    std::unique_ptr<Camera> camera = std::make_unique<SimulatedCamera>();
    camera->start();
    if (argc == 2 && std::string(argv[1]) == "--preview") {
        preview(*camera);
        return 0;
    }
    if (!walkRoom(*camera)) return 1;
    camera->stop();
    const std::vector<Pose> slide = {{-0.6, 0}, {0, 0}, {0.6, 0}};
    const std::vector<Pose> turn = {{0, -20}, {0, 0}, {0, 20}};
    if (!scan(slide, "raw.ply", "aligned.ply")) return 1;
    if (!scan(turn, "turn_raw.ply", "turn_aligned.ply")) return 1;
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
