#include "recording.hpp"
#include "geometry.hpp"
#include "reproject.hpp"
#include "tracker3d.hpp"
#include <open3d/geometry/TriangleMesh.h>
#include <open3d/io/TriangleMeshIO.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace o3 = open3d;

struct Crop {
    int left, top, right, bottom;
    double nearM, farM;
};

// Use the entire image for tracking, even if the requested crop is small.
// The crop stays in frame one's coordinates, so we require that exact anchor.
void alignFrames(std::vector<DepthFrame>& frames) {
    // Only ICP is downsampled. Reproject all original pixels for thin details.
    constexpr double icpVoxelMeters = .03;
    atlas::Tracker3D tracker(icpVoxelMeters, atlas::YawMode::InitialGuess, atlas::ReferenceMode::Keyframe);
    std::vector<DepthFrame> aligned;
    for (auto& frame : frames) {
        // .atlas stores depth only. Let ICP estimate both rotation and translation.
        const auto estimate = tracker.update(frame);
        if (!estimate.accepted()) {
            if (aligned.empty())
                throw std::runtime_error("Cannot anchor alignment to first frame: " +
                                         std::string(estimate.rejection));
            if (estimate.state == atlas::TrackingState::RestartRequired) break;
            continue;
        }
        if (!aligned.empty())
            frame.meters = atlas::reprojectDepth(frame, estimate.pose);
        aligned.push_back(std::move(frame));
    }
    std::cout << "Aligned " << aligned.size() << "/" << frames.size() << " frames to frame 1.\n";
    if (aligned.size() < 3) throw std::runtime_error("Need at least three tracked frames.");
    frames = std::move(aligned);
}

struct SurfaceOptions {
    bool consensus = false;
    bool neighbors = false;
    bool edges = false;
    bool fillSmallGaps = false;
};

// A fixed disparity error gives roughly quadratic depth error. Each check
// keeps its original minimum. The coefficient and 8 cm cap are experimental.
double depthLimit(double meters, double minimum, bool adaptive) {
    if (!adaptive) return minimum;
    return std::clamp(.01 * meters * meters, minimum, .08);
}

// Fixed or reprojected views. A pixel must repeatedly measure the same surface.
// Reject unstable rays before applying the depth crop so rare outliers
// cannot become the foreground just because the background is far away.
std::vector<float> consensus(const std::vector<DepthFrame>& frames, Crop crop, bool adaptive) {
    const auto& first = frames.front();
    // Require valid depth in at least 1/3 of the frames, with at least
    // 1/5 of all frames near the median. These are heuristics.
    std::vector<float> result(first.meters.size(), 0);
    std::vector<double> samples;
    for (int y = crop.top; y < crop.bottom; ++y) {
        for (int x = crop.left; x < crop.right; ++x) {
            const int i = y * first.width + x;
            samples.clear();
            for (const auto& frame : frames)
                if (frame.meters[i] > 0) samples.push_back(frame.meters[i]);
            if (samples.size() * 3 < frames.size()) continue;
            auto middle = samples.begin() + samples.size() / 2;
            std::nth_element(samples.begin(), middle, samples.end());
            const double z = *middle;
            if (z < crop.nearM || z > crop.farM) continue;
            const double tolerance = depthLimit(z, .03, adaptive);
            double sum = 0;
            size_t count = 0;
            for (double value : samples) {
                if (std::abs(value - z) <= tolerance) {
                    sum += value;
                    ++count;
                }
            }
            if (count * 5 >= frames.size()) result[i] = static_cast<float>(sum / count);
        }
    }
    return result;
}

// Estimate short missing runs only between similar depths. Both passes read
// the same input so an estimate can never become an endpoint for another gap.
std::vector<float> fillSmallGaps(const std::vector<float>& depth, int width, int height) {
    constexpr int maxGap = 6;
    constexpr float tolerance = .03f;
    auto result = depth;
    auto scan = [&](int start, int stride, int length) {
        int left = -1;
        for (int right = 0; right < length; ++right) {
            const float b = depth[start + right * stride];
            if (!b) continue;
            const int span = right - left;
            if (left >= 0 && span > 1 && span <= maxGap + 1) {
                const float a = depth[start + left * stride];
                if (std::abs(a - b) <= tolerance) {
                    for (int step = 1; step < span; ++step) {
                        const float estimate = a + (b - a) * step / span;
                        float& value = result[start + (left + step) * stride];
                        if (!value) value = estimate;
                        else if (std::abs(value - estimate) <= tolerance)
                            value = (value + estimate) / 2;
                        else value = 0; // Horizontal and vertical estimates disagree.
                    }
                }
            }
            left = right;
        }
    };
    for (int y = 0; y < height; ++y) scan(y * width, 1, width);
    for (int x = 0; x < width; ++x) scan(x, width, height);
    return result;
}

std::shared_ptr<o3::geometry::TriangleMesh> reconstruct(const std::vector<DepthFrame>& frames,
                                                       Crop crop, SurfaceOptions limits) {
    const auto& f = frames.front();
    const auto& k = f.intrinsics;
    const auto stable = consensus(frames, crop, limits.consensus);
    std::vector<float> depth(stable.size());
    // Average nearby depths on the same side of an edge before optional interpolation.
    for (int y = 0; y < f.height; ++y) {
        for (int x = 0; x < f.width; ++x) {
            const int i = y * f.width + x;
            if (!stable[i]) continue;
            double sum = 0;
            int count = 0;
            for (int v = std::max(0, y-3); v <= std::min(f.height-1, y+3); ++v)
                for (int u = std::max(0, x-3); u <= std::min(f.width-1, x+3); ++u) {
                    const float z = stable[v*f.width+u];
                    // Use the nearer surface so a distant background cannot loosen the check.
                    const double tolerance = depthLimit(std::min(z, stable[i]), .025, limits.neighbors);
                    if (z > 0 && std::abs(z - stable[i]) < tolerance) {
                        sum += z;
                        ++count;
                    }
                }
            if (count >= 8) depth[i] = static_cast<float>(sum/count);
        }
    }

    if (limits.fillSmallGaps) depth = fillSmallGaps(depth, f.width, f.height);

    // Keep the image grid as a lookup into the compact vertex list.
    auto mesh = std::make_shared<o3::geometry::TriangleMesh>();
    std::vector<int> ids(f.meters.size(), -1);
    for (int y = 0; y < f.height; ++y) {
        for (int x = 0; x < f.width; ++x) {
            int i = y * f.width + x;
            if (!depth[i]) continue;
            const auto point = makePoint(x, y, depth[i], k);
            ids[i] = static_cast<int>(mesh->vertices_.size());
            // OBJ convention for this viewer: Y up and negative Z forward.
            mesh->vertices_.emplace_back(point.x, point.y, -point.z);
        }
    }
    // Reject missing vertices and jumps between foreground and background.
    // Split each pixel quad along the diagonal with the smaller depth jump.
    auto edge = [&](int a, int b) {
        return ids[a] < 0 || ids[b] < 0 ? 1. : std::abs(depth[a]-depth[b]);
    };
    auto face = [&](int a, int b, int c) {
        if (ids[a] < 0 || ids[b] < 0 || ids[c] < 0) return;
        const auto nearest = std::min({depth[a], depth[b], depth[c]});
        const auto farthest = std::max({depth[a], depth[b], depth[c]});
        if (farthest - nearest <= depthLimit(nearest, .03, limits.edges))
            mesh->triangles_.emplace_back(ids[a],ids[b],ids[c]);
    };
    for (int y = 1; y < f.height; ++y) {
        for (int x = 1; x < f.width; ++x) {
            int d = y*f.width+x, c = d-1, b = d-f.width, a = b-1;
            if (edge(a,d) < edge(b,c)) {
                face(a,c,d); face(a,d,b);
            } else {
                face(a,c,b); face(c,d,b);
            }
        }
    }
    if (mesh->triangles_.empty()) throw std::runtime_error("No surface in the selected region.");
    // Suppress tiny disconnected patches before smoothing the surviving mesh.
    const auto [labels, counts, areas] = mesh->ClusterConnectedTriangles();
    std::vector<bool> remove;
    for (int id : labels) remove.push_back(counts[id] < 130);
    mesh->RemoveTrianglesByMask(remove);
    mesh->RemoveUnreferencedVertices();
    if (mesh->triangles_.empty()) throw std::runtime_error("No connected surface. Check crop and camera stability.");
    mesh = mesh->FilterSmoothTaubin(5);
    mesh->ComputeVertexNormals();
    mesh->triangle_normals_.clear();  // Wavefront OBJ exports per-vertex normals.
    return mesh;
}
}

int main(int argc, char** argv) try {
    constexpr auto usage = "Usage: atlas_surface clip.atlas output.obj left top right bottom near_m far_m "
                           "[--align] [--adaptive-consensus] [--adaptive-neighbors] [--adaptive-edges] "
                           "[--fill-small-gaps]";
    if (argc < 9) throw std::invalid_argument(usage);
    bool align = false;
    SurfaceOptions limits;
    for (int i = 9; i < argc; ++i) {
        const std::string option(argv[i]);
        if (option == "--align" && !align) align = true;
        else if (option == "--adaptive-consensus" && !limits.consensus) limits.consensus = true;
        else if (option == "--adaptive-neighbors" && !limits.neighbors) limits.neighbors = true;
        else if (option == "--adaptive-edges" && !limits.edges) limits.edges = true;
        else if (option == "--fill-small-gaps" && !limits.fillSmallGaps) limits.fillSmallGaps = true;
        else throw std::invalid_argument(usage);
    }
    const std::filesystem::path out(argv[2]);
    if (out.extension() != ".obj" || std::filesystem::exists(out))
        throw std::invalid_argument("Choose a new .obj file.");
    const Crop crop{std::stoi(argv[3]),std::stoi(argv[4]),std::stoi(argv[5]),std::stoi(argv[6]),
                    std::stod(argv[7]),std::stod(argv[8])};
    PlaybackCamera source(argv[1]);
    source.start();
    std::vector<DepthFrame> frames;
    while (auto next = source.capture()) {
        if ((frames.size()+1)*next->meters.size() > 16000000 || frames.size() >= 120)
            throw std::runtime_error("Use a shorter clip.");
        if (!frames.empty()) {
            const auto& f = frames.front();
            const auto& a = f.intrinsics;
            const auto& b = next->intrinsics;
            if (f.width != next->width || f.height != next->height || a.fx != b.fx ||
                a.fy != b.fy || a.cx != b.cx || a.cy != b.cy || next->sequence <= frames.back().sequence)
                throw std::runtime_error("Inconsistent camera calibration, size or sequence.");
        }
        frames.push_back(std::move(*next));
    }
    source.stop();
    if (frames.size() < 3) throw std::runtime_error("Need at least three frames.");
    if (crop.left < 0 || crop.top < 0 || crop.right > frames[0].width || crop.bottom > frames[0].height ||
        crop.left >= crop.right || crop.top >= crop.bottom || !(crop.nearM >= .1 && crop.nearM < crop.farM && crop.farM <= 5))
        throw std::invalid_argument("Invalid pixel crop or depth range (0.1 to 5 m).");
    if (align) alignFrames(frames);
    auto mesh = reconstruct(frames, crop, limits);
    if (!o3::io::WriteTriangleMesh(out.string(), *mesh, false, false, true, false, false))
        throw std::runtime_error("Mesh export failed.");
    std::cout << frames.size() << " frames, " << mesh->vertices_.size() << " vertices, "
              << mesh->triangles_.size() << " triangles. Extents (m): "
              << (mesh->GetMaxBound()-mesh->GetMinBound()).transpose() << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
