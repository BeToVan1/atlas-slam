#include "voxel_map.hpp"
#include <filesystem>
#include "tracker3d.hpp"
#include "pivot_tracker.hpp"
#include "room_scan.hpp"
#include "rotation3d.hpp"
#include "recording.hpp"
#include "capture_stream.hpp"
#ifdef ATLAS_WITH_DEPTHAI
#include "oak_camera.hpp"
#include "room_preview.hpp"
#endif
#include "simulated_camera.hpp"
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include <cstdio>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>

// Local binary stream. Write fields explicitly to avoid struct padding and
// Eigen's column-major layout. Rejected frames carry only the held pose and state.
void sendFrame(std::uint64_t sequence, const atlas::Estimate& result, const atlas::Cloud& scan,
               const atlas::VoxelMap* map) {
    const auto points = map ? map->size() : scan.points_.size();
    if (points > 16 * 1024 * 1024) throw std::runtime_error("Map exceeds viewer packet limit");
    const std::uint32_t count = result.accepted() ? static_cast<std::uint32_t>(points) : 0;
    std::cout.write("ATV2", 4);
    std::cout.write(reinterpret_cast<const char*>(&sequence), sizeof(sequence));
    std::cout.write(reinterpret_cast<const char*>(&count), sizeof(count));
    std::cout.put(static_cast<char>(result.state));

    std::vector<double> data;
    data.reserve(12 + 3 * count);
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 4; ++col)
            data.push_back(result.pose.matrix()(row, col));
    auto append = [&](const Eigen::Vector3d& world) {
        data.insert(data.end(), world.data(), world.data() + 3);
    };
    if (count) {
        if (map) map->forEachPoint(append);
        else for (const auto& point : scan.points_) append(result.pose * point);
    }
    std::cout.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(double));
    std::cout.flush();
}

int main(int argc, char** argv) try {
    bool live = false, viewer = false, customWidth = false, timing = false;
    bool stationaryReplay = false, preview = false, pivot = false;
    int minFrames = 0, confirmWindow = 0;
    std::string subpixel;
    double width = 0.10, icpVoxel = 0, maxDepth = 0;
    std::string input, output, roomPath;
    const char* usage = "Usage: atlas_track --live --room-preview [--pivot] --room scan.room | atlas_track [--room scan.room] [--live --viewer [--max-depth meters] [--min-frames N] [--confirm-window N] [--subpixel off|3]] [--timing] [--stationary-replay] [--icp-voxel meters] [--viewer] [--export map.ply [--voxel meters]] [recording.atlas]";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--live") live = true;
        else if (arg == "--room" && i + 1 < argc && roomPath.empty()) roomPath = argv[++i];
        else if (arg == "--viewer") viewer = true;
        else if (arg == "--room-preview") preview = true;
        else if (arg == "--pivot") pivot = true;
        else if (arg == "--stationary-replay") stationaryReplay = true;
        else if (arg == "--timing") timing = true;
        else if (arg == "--subpixel" && i + 1 < argc && subpixel.empty()) {
            subpixel = argv[++i];
            if (subpixel != "off" && subpixel != "3") throw std::invalid_argument(usage);
        } else if (arg == "--min-frames" && i + 1 < argc && minFrames == 0) {
            const std::string value = argv[++i];
            std::size_t used;
            minFrames = std::stoi(value, &used);
            if (used != value.size() || minFrames < 1) throw std::invalid_argument(usage);
        } else if (arg == "--confirm-window" && i + 1 < argc && confirmWindow == 0) {
            const std::string value = argv[++i];
            std::size_t used;
            confirmWindow = std::stoi(value, &used);
            if (used != value.size() || confirmWindow < 1 || confirmWindow > 64)
                throw std::invalid_argument(usage);
        } else if (arg == "--max-depth" && i + 1 < argc && maxDepth == 0) {
            const std::string value = argv[++i];
            std::size_t used;
            maxDepth = std::stod(value, &used);
            if (used != value.size() || !std::isfinite(maxDepth) || maxDepth <= 0)
                throw std::invalid_argument(usage);
        } else if (arg == "--icp-voxel" && i + 1 < argc && icpVoxel == 0) {
            const std::string value = argv[++i];
            std::size_t used;
            icpVoxel = std::stod(value, &used);
            if (used != value.size() || !std::isfinite(icpVoxel) || icpVoxel <= 0)
                throw std::invalid_argument(usage);
        } else if (arg == "--export" && i + 1 < argc && output.empty()) {
            output = argv[++i];
            if (std::filesystem::path(output).extension() != ".ply") throw std::invalid_argument(usage);
            if (std::filesystem::exists(output)) throw std::runtime_error("Output already exists: " + output);
        } else if (arg == "--voxel" && i + 1 < argc && !customWidth) {
            const std::string value = argv[++i];
            std::size_t used;
            width = std::stod(value, &used);
            if (used != value.size()) throw std::invalid_argument(usage);
            customWidth = true;
        } else if (arg.rfind("-", 0) != 0 && input.empty()) input = arg;
        else throw std::invalid_argument(usage);
    }
    // Depth-only stationary clips have no IMU. Supply a known zero turn to
    // exercise the live registration path without claiming measured rotation.
    if (stationaryReplay) {
        if (input.empty() || live) throw std::invalid_argument(usage);
        if (icpVoxel == 0) icpVoxel = .04;
        std::cerr << "Stationary replay assumes identity rotation (no recorded IMU).\n";
    }
    // Playback already contains depth values computed by the camera.
    if (!subpixel.empty() && (!live || !input.empty())) throw std::invalid_argument(usage);
    if (pivot && (!preview || !input.empty() || timing || icpVoxel)) throw std::invalid_argument(usage);
    if (preview) {
        if (!live || viewer || roomPath.empty() || maxDepth || minFrames || confirmWindow)
            throw std::invalid_argument(usage);
#ifndef ATLAS_WITH_DEPTHAI
        throw std::runtime_error("Room preview requires DepthAI and OpenCV.");
#endif
    }
    if ((maxDepth || minFrames || confirmWindow) && !live && output.empty()) throw std::invalid_argument(usage);
    if (live) {
        if ((!viewer && !preview) || !output.empty()) throw std::invalid_argument(usage);
        if (!customWidth) width = .05;
        if (icpVoxel == 0) icpVoxel = .04;
    }
    std::unique_ptr<atlas::VoxelMap> map;
    if ((live && viewer) || !output.empty()) map = std::make_unique<atlas::VoxelMap>(width, maxDepth, minFrames ? minFrames : 1, confirmWindow);
    else if (customWidth) throw std::invalid_argument(usage);
#ifdef _WIN32
    if (viewer && _setmode(_fileno(stdout), _O_BINARY) == -1)
        throw std::runtime_error("Cannot open binary output");
#endif
    std::unique_ptr<Camera> camera;
    if (!input.empty()) camera = std::make_unique<PlaybackCamera>(input);
    else if (live) {
#ifdef ATLAS_WITH_DEPTHAI
        OakOptions options;
        options.liveYaw = true;
        options.subpixel = SubpixelMode::ThreeBits;
        if (!subpixel.empty())
            options.subpixel = subpixel == "3" ? SubpixelMode::ThreeBits : SubpixelMode::Off;
        options.decimation = 1;
        options.filters = FilterMode::Off;
        camera = makeOakCamera(options);
#else
        throw std::runtime_error("Build with DepthAI and Open3D for live OAK capture.");
#endif
    } else camera = std::make_unique<SimulatedCamera>();

    // Existing recordings contain depth only, so preserve their original tracking path.
    const bool liveOak = live && input.empty();
    const bool keyframes = liveOak || stationaryReplay;
    std::unique_ptr<atlas::RoomScan> room;
    if (!roomPath.empty()) room = std::make_unique<atlas::RoomScan>(roomPath);
    atlas::LiveRotation rotation;
    atlas::PivotTracker pivotTracker;
    atlas::Tracker3D tracker(icpVoxel, atlas::YawMode::InitialGuess,
        keyframes ? atlas::ReferenceMode::Keyframe : atlas::ReferenceMode::PreviousFrame,
        keyframes ? .30 : .40);
    // The capture worker owns camera start/stop. Replays must process every frame.
    std::unique_ptr<CaptureStream> stream;
    if (live) {
        const auto policy = input.empty() ? CaptureStream::Policy::Latest : CaptureStream::Policy::KeepAll;
        stream = std::make_unique<CaptureStream>(*camera, policy);
    } else camera->start();
    if (!viewer && !map && !preview) std::cout << std::setprecision(12) << "frame,x,y,z,qx,qy,qz,qw,overlap,rmse_m,assisted,state\n";
    int count = 0;
    using Clock = std::chrono::steady_clock;
    double totalMs = 0;
    int accepted = 0;
    std::size_t fullPoints = 0, trackingPoints = 0;
    bool anchored = false;
    while (auto frame = stream ? stream->next() : camera->capture()) {
        const auto start = timing ? Clock::now() : Clock::time_point{};
        std::optional<Eigen::Quaterniond> turn;
        if (liveOak) turn = rotation.next(frame->gyro.get());
        if (stationaryReplay) turn = Eigen::Quaterniond::Identity();
        const auto result = pivot ? pivotTracker.update(*frame, turn)
                            : keyframes ? tracker.updateWithRotation(*frame, turn)
                                      : tracker.update(*frame, frame->yawRadians);
        if (timing) {
            totalMs += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            if (result.accepted()) {
                ++accepted;
                fullPoints += tracker.lastScan().points_.size();
                trackingPoints += tracker.trackingPoints();
            }
        }
        ++count;
        if (room && result.accepted()) {
            const bool spaceLeft = pivot ? room->samplePivot(*frame, result.pose)
                                         : room->sample(*frame, result.pose);
            if (!spaceLeft) {
                std::cerr << "Room scan reached 600 saved views.\n";
                break;
            }
        }
#ifdef ATLAS_WITH_DEPTHAI
        if (preview) {
            if (!atlas::showRoomPreview(*frame, result.state, room->savedViews(), pivot)) break;
            if (result.state == atlas::TrackingState::RestartRequired) {
                std::cerr << "Recording stopped (" << result.rejection
                          << "). Start a new scan to continue.\n";
                break;
            }
            continue;
        }
#endif
        if (map) map->integrate(result, tracker.lastScan());
        if (viewer) {
            sendFrame(frame->sequence, result, tracker.lastScan(), map.get());
            if (!std::cout) throw std::runtime_error("Viewer disconnected");
            if (live && result.state == atlas::TrackingState::RestartRequired) break;
        }
        if (viewer || map) continue;
        const auto& t = result.pose.translation();
        const Eigen::Quaterniond q(result.pose.linear());
        std::cout << frame->sequence << ',' << t.x() << ',' << t.y() << ',' << t.z()
                  << ',' << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w();
        if (!anchored || !result.accepted()) std::cout << ",,";
        else std::cout << ',' << result.overlap << ',' << result.rmse;
        anchored = anchored || result.accepted();
        std::cout << ',' << (result.state == atlas::TrackingState::Assisted)
                  << ',' << static_cast<int>(result.state) << '\n';
    }
    if (stream) stream.reset();
    else camera->stop();
    if (!count) throw std::runtime_error("No frames in recording");
    if (preview) {
        if (room->savedViews() < 3)
            throw std::runtime_error("Too few tracked views to reconstruct. Try another scan.");
        std::cout << "Saved " << room->savedViews() << " views to " << roomPath << '\n';
    }
    if (timing) {
        const auto& t = tracker.timingTotals();
        std::cerr << "Mean ms/update: cloud=" << t.cloudMs / count << " voxel=" << t.voxelMs / count
                  << " normals=" << t.normalsMs / count << " coarse=" << t.coarseMs / count
                  << " fine=" << t.fineMs / count << '\n';
        std::cerr << "Tracker updates=" << count << " accepted=" << accepted
                  << " mean_ms=" << totalMs / count;
        if (accepted) std::cerr << " mean_scan_points=" << double(fullPoints) / accepted
                                << " mean_icp_points=" << double(trackingPoints) / accepted;
        if (totalMs > 0) std::cerr << " updates_per_second=" << 1000.0 * count / totalMs;
        std::cerr << '\n';
    }
    if (!output.empty()) {
        map->save(output);
        std::cerr << "samples=" << map->samples() << " voxels=" << map->size()
                  << " raw_xyz_bytes=" << map->samples() * 3 * sizeof(double)
                  << " map_bytes=" << map->memory().current << " peak_bytes=" << map->memory().peak << '\n';
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
