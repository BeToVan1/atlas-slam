#include "visual_motion.hpp"
#include "keyframe_photos.hpp"
#include <open3d/pipelines/registration/GlobalOptimization.h>
#include <open3d/pipelines/registration/PoseGraph.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace {
namespace fs = std::filesystem;
namespace reg = open3d::pipelines::registration;
using atlas::Pose3D;

bool validPose(const Pose3D& pose) {
    return pose.matrix().allFinite() && pose.linear().isUnitary(1e-5) &&
           pose.linear().determinant() > 0;
}

// Match in both directions. The two measurements should nearly undo each other.
// The tracker is a rough sanity check, never a demand that the loop ends at zero.
std::optional<Pose3D> measure(const RgbdFrame& current, const RgbdFrame& earlier,
                              const Pose3D& expected) {
    const auto forward = atlas::visualMotion(current, earlier.bgr);
    if (!forward) return std::nullopt;
    const Pose3D difference = expected.inverse() * *forward;
    if (difference.translation().norm() > .50 ||
        Eigen::AngleAxisd(difference.linear()).angle() > 20 * CV_PI / 180.) return std::nullopt;
    const auto reverse = atlas::visualMotion(earlier, current.bgr);
    if (!reverse) return std::nullopt;
    const Pose3D roundTrip = *reverse * *forward;
    if (roundTrip.translation().norm() > .04 ||
        Eigen::AngleAxisd(roundTrip.linear()).angle() > 2 * CV_PI / 180.) return std::nullopt;
    return forward;
}

// ATR1 has a 44-byte header and each view stores sequence, 3x4 pose and depth.
constexpr std::size_t header = 44, prefix = 104;

template<class T> T read(std::istream& input) {
    T value;
    input.read(reinterpret_cast<char*>(&value), sizeof(value));
    return value;
}

reg::PoseGraph buildGraph(const fs::path& folder, std::size_t& stride) {
    std::ifstream file(folder / "depth.room", std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    char magic[4];
    file.read(magic, 4);
    const int w = read<std::int32_t>(file), h = read<std::int32_t>(file);
    const Intrinsics k{read<double>(file), read<double>(file), read<double>(file), read<double>(file)};
    if (std::string(magic, 4) != "ATR1" || w < 3 || h < 3 || w > 4096 || h > 4096 ||
        !(k.fx > 0 && k.fy > 0) || !std::isfinite(k.fx + k.fy + k.cx + k.cy))
        throw std::runtime_error("Invalid keyframe calibration");
    stride = prefix + 2 * w * h;
    const auto bytes = fs::file_size(folder / "depth.room") - header;
    if (bytes % stride || bytes / stride < 2 || bytes / stride > 600)
        throw std::runtime_error("Expected 2 to 600 complete keyframes");
    const int count = static_cast<int>(bytes / stride);
    atlas::KeyframePhotos photos(folder);

    reg::PoseGraph graph;
    // A sweep may continue past the start or skip a view. Test nearby
    // photos at both ends instead of relying on the very last photo.
    constexpr int window = 5;
    std::vector<RgbdFrame> opening;
    RgbdFrame previous{}, older{};
    std::vector<std::uint16_t> mm(w * h);
    for (int i = 0; i < count; ++i) {
        const auto sequence = read<std::uint64_t>(file);
        Pose3D pose = Pose3D::Identity();
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c) pose.matrix()(r,c) = read<double>(file);
        if (!validPose(pose)) throw std::runtime_error("Invalid tracked pose");
        file.read(reinterpret_cast<char*>(mm.data()), mm.size() * sizeof(mm[0]));
        RgbdFrame current{{sequence, w, h, k, {}}, photos.next(i, sequence, w, h), 0, 0};
        current.depth.meters.reserve(mm.size());
        for (auto z : mm) current.depth.meters.push_back(z * .001);

        graph.nodes_.emplace_back(pose.matrix());
        // Poses map cameras to the world. Edge i -> j maps camera i to camera j.
        auto connect = [&](int j, const RgbdFrame& other) {
            const Pose3D expected = Pose3D(graph.nodes_[j].pose_).inverse() * pose;
            if (j == i - 1)
                graph.edges_.emplace_back(i, j, expected.matrix(), Eigen::Matrix6d::Identity(), false);
            const auto visual = measure(current, other, expected);
            if (visual)
                graph.edges_.emplace_back(i, j, visual->matrix(), Eigen::Matrix6d::Identity(), true);
        };
        if (i >= 1) connect(i - 1, previous);
        if (i >= 2) connect(i - 2, older);
        if (i >= count - window) {
            for (int j = 0; j < static_cast<int>(opening.size()); ++j) {
                if (i - j <= 2) continue;  // Already connected above.
                const Pose3D delta = Pose3D(graph.nodes_[j].pose_).inverse() * pose;
                const bool endpoints = j == 0 && i == count - 1;
                if (endpoints || (i - j >= 10 && delta.translation().norm() < .5 &&
                                  Eigen::AngleAxisd(delta.linear()).angle() < 25 * CV_PI / 180.))
                    connect(j, opening[j]);
            }
        }
        if (i < window) opening.push_back(current);
        older = std::move(previous);
        previous = std::move(current);
    }
    photos.finish();
    return graph;
}
}

int main(int argc, char** argv) try {
    if (argc != 3) throw std::invalid_argument("Usage: atlas_refine KEYFRAME_DIRECTORY NEW_FILE.room");
    const fs::path folder(argv[1]), output(argv[2]);
    if (output.extension() != ".room" || fs::exists(output))
        throw std::invalid_argument("Choose a new .room file");
    std::size_t stride;
    auto graph = buildGraph(folder, stride);
    const auto count = graph.nodes_.size();
    const auto matches = graph.edges_.size() - (count - 1);
    if (!matches) throw std::runtime_error("No reliable visual matches. Keep the original scan.");
    // Keep the first camera fixed. Open3D may downweight or prune visual edges.
    reg::GlobalOptimizationOption options;
    options.reference_node_ = 0;
    reg::GlobalOptimization(graph, reg::GlobalOptimizationLevenbergMarquardt(), {}, options);
    const auto retained = graph.edges_.size() - (count - 1);
    if (!retained) throw std::runtime_error("No visual edges survived optimization");
    for (const auto& node : graph.nodes_)
        if (!validPose(Pose3D(node.pose_))) throw std::runtime_error("Invalid optimized pose");

    // Keep every original depth sample and sequence number intact.
    fs::copy_file(folder / "depth.room", output);
    std::fstream file(output, std::ios::in | std::ios::out | std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    for (std::size_t i = 1; i < count; ++i) {
        file.seekp(header + i * stride + sizeof(std::uint64_t));
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c) {
                const double value = graph.nodes_[i].pose_(r,c);
                file.write(reinterpret_cast<const char*>(&value), sizeof(value));
            }
    }
    file.close();
    std::cout << count << " poses, " << retained << "/" << matches << " visual edges retained\n";
    if (count > 3) {
        bool linked = false;
        int closures = 0;
        for (const auto& edge : graph.edges_)
            if (edge.source_node_id_ - edge.target_node_id_ > 2) {
                ++closures;
                if (edge.source_node_id_ == int(count) - 1 && edge.target_node_id_ == 0) linked = true;
            }
        std::cout << "Loop matches retained: " << closures << '\n';
        std::cout << "First-to-last visual match " << (linked ? "retained" : "absent") << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
