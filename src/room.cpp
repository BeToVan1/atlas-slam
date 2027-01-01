#include "room_scan.hpp"
#ifdef ATLAS_WITH_RGBD
#include "depth_gaps.hpp"
#include "keyframe_photos.hpp"
#include <opencv2/imgproc.hpp>
#endif
#include "stationary_check.hpp"
#ifdef ATLAS_WITH_PANORAMA
#include "panorama.hpp"
#endif
#include "depth_consensus.hpp"
#include "simulated_camera.hpp"
#include <open3d/camera/PinholeCameraIntrinsic.h>
#include <open3d/geometry/PointCloud.h>
#include <open3d/geometry/RGBDImage.h>
#include <open3d/geometry/TriangleMesh.h>
#include <open3d/io/TriangleMeshIO.h>
#include <open3d/pipelines/integration/ScalableTSDFVolume.h>
#include <open3d/pipelines/integration/UniformTSDFVolume.h>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace {
namespace o3 = open3d;
namespace fusion = o3::pipelines::integration;
using atlas::Pose3D;

// Render the existing box room with known poses. This checks fusion separately
// from camera tracking, including the signs of all three coordinate axes.
void simulate(const std::string& path) {
    atlas::RoomScan scan(path, true);
    DepthFrame f{0, 160, 120, {105,105,79.5,59.5}, {}};
    const std::vector<Eigen::Vector3d> positions = {
        {-.85, 0, .75}, {1.05, 0, -.75}, {-1.9, -.25, -.9}, {.5, .35, 1.35}
    };
    for (const auto& eye : positions) {
        for (double pitch : {-42., 0., 38.}) {
            for (int yaw = 0; yaw < 360; yaw += 20) {
                const auto pose = atlas::cameraPose(eye, yaw, pitch, 0);
                f.meters.clear();
                for (int row = 0; row < f.height; ++row) {
                    for (int col = 0; col < f.width; ++col) {
                        const auto p = makePoint(col, row, 1, f.intrinsics);
                        const Eigen::Vector3d ray = pose.linear() * Eigen::Vector3d(p.x,p.y,p.z);
                        f.meters.push_back(nearestDepth({eye.x(),1.35+eye.y(),eye.z()}, {ray.x(),ray.y(),ray.z()}));
                    }
                }
                ++f.sequence;
                scan.add(f, pose);
            }
        }
    }
}

template<class T> T read(std::istream& in) {
    T value;
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    return value;
}

// Ignore isolated matches and mixed foreground/background measurements.
void filterDepth(const std::vector<std::uint16_t>& mm, o3::geometry::Image& depth) {
    const int w = depth.width_, h = depth.height_;
    auto* output = depth.PointerAs<float>();
    std::fill_n(output, mm.size(), 0.f);
    for (int y = 1; y < h-1; ++y) {
        for (int x = 1; x < w-1; ++x) {
            const int i = y*w+x, z = mm[i];
            if (z < 250 || z > 4000) continue;
            int support = 0, sum = 0;
            for (int row : {-w,0,w}) {
                for (int col = -1; col <= 1; ++col) {
                    const int other = mm[i+row+col];
                    if (std::abs(z-other) <= 25+z/50) {
                        ++support;
                        sum += other;
                    }
                }
            }
            if (support >= 5) output[i] = sum / (1000.f * support);
        }
    }
}

// Project voxel centers into a confirmed depth image. A distant background
// reading can contradict a real foreground hit when stereo or poses are noisy.
// Give that free-space evidence a smaller vote, while still allowing repeated
// observations to clear an old surface. This heuristic can retain false hits.
void integrateForeground(fusion::UniformTSDFVolume& volume, const Eigen::Matrix4d& extrinsic,
                         const Intrinsics& k, const o3::geometry::Image& image,
                         const std::uint8_t* rgb = nullptr) {
    const float* depth = image.PointerAs<float>();
    const int w = image.width_, h = image.height_, n = volume.resolution_;
    const double size = volume.voxel_length_;
    const float truncation = static_cast<float>(volume.sdf_trunc_);
    // Full-resolution color frames have less filtering than the depth-only
    // consensus pass. Let repeated distant readings clear more stray hits.
    const float freeSpaceWeight = rgb ? .20f : .10f;

    // Transform once, then step by one voxel along each camera-space axis.
    const Eigen::Vector3d start = volume.origin_ + Eigen::Vector3d::Constant(.5*size);
    const auto rotation = extrinsic.block<3,3>(0,0);
    const Eigen::Matrix3f step = (size*rotation).cast<float>();
    const Eigen::Vector3f base = (rotation*start + extrinsic.block<3,1>(0,3)).cast<float>();
    const float fx = float(k.fx), fy = float(k.fy), cx = float(k.cx), cy = float(k.cy);

    // Each worker owns a disjoint X slice. Frames still integrate in order.
#ifdef _OPENMP
#pragma omp parallel for if(n > 16)
#endif
    for (int x = 0; x < n; ++x) {
        for (int y = 0; y < n; ++y) {
            Eigen::Vector3f q = base + step.col(0)*float(x) + step.col(1)*float(y);
            for (int z = 0; z < n; ++z, q += step.col(2)) {
                if (q.z() <= 0 || q.z() > 4.f + truncation) continue;
                const float invZ = 1.f/q.z();
                const float u = q.x()*invZ*fx + cx + .5f;
                const float v = q.y()*invZ*fy + cy + .5f;
                if (!(u >= 0 && u < w && v >= 0 && v < h)) continue;
                const int pixel = int(v)*w+int(u);
                const float measured = depth[pixel];
                if (!measured) continue;

                // Convert forward depth error to distance along the viewing ray.
                const float sdf = (measured-q.z()) * (q.norm()*invZ) / truncation;
                if (sdf <= -1.f) continue;  // Hidden behind the measured surface.
                const float weight = sdf >= 1.f ? freeSpaceWeight : 1.f;
                auto& cell = volume.voxels_[volume.IndexOf(x,y,z)];
                if (rgb) {
                    const auto* color = rgb + 3*pixel;
                    const Eigen::Vector3d sample(color[0], color[1], color[2]);
                    cell.color_ += (sample-cell.color_) * (weight/(cell.weight_+weight));
                }
                cell.tsdf_ = (cell.tsdf_*cell.weight_ + std::min(sdf,1.f)*weight)
                             / (cell.weight_+weight);
                cell.weight_ += weight;
            }
        }
    }
}

// Update only blocks near this frame's measured surfaces. Unlike the dense
// grid, a distant background reading cannot clear a block outside this band.
void integrateSparse(fusion::ScalableTSDFVolume& grid, const Eigen::Matrix4d& extrinsic,
                     const Intrinsics& k, const o3::camera::PinholeCameraIntrinsic& lens,
                     const o3::geometry::RGBDImage& image, bool preserveNear) {
    // Our float depths are already meters. Use scale 1 for block selection.
    const auto cloud = o3::geometry::PointCloud::CreateFromDepthImage(image.depth_, lens, extrinsic, 1., 4.1);
    const double side = grid.volume_unit_length_;
    const double band = grid.sdf_trunc_;
    std::unordered_set<Eigen::Vector3i, o3::utility::hash_eigen<Eigen::Vector3i>> touched;
    for (const auto& p : cloud->points_) {
        if (!p.allFinite() || p.cwiseAbs().maxCoeff() > 1e6)
            throw std::runtime_error("Invalid room point for sparse fusion");
        // Floor assigns a point just left of the origin to block -1, not 0.
        const Eigen::Vector3i lo = ((p.array()-band)/side).floor().cast<int>();
        const Eigen::Vector3i hi = ((p.array()+band)/side).floor().cast<int>();
        for (int x = lo.x(); x <= hi.x(); ++x)
            for (int y = lo.y(); y <= hi.y(); ++y)
                for (int z = lo.z(); z <= hi.z(); ++z)
                    touched.emplace(x,y,z);
    }

    // Allocate on one thread. The grid owns the blocks and each worker writes
    // a different block. Limit voxel storage separately from the output mesh.
    const int n = grid.volume_unit_resolution_;
    const auto blockBytes = sizeof(o3::geometry::TSDFVoxel) * n * n * n;
    constexpr std::size_t budget = 4ULL * 1024 * 1024 * 1024;
    std::vector<fusion::UniformTSDFVolume*> blocks;
    blocks.reserve(touched.size());
    for (const auto& index : touched) {
        auto& unit = grid.volume_units_[index];
        if (!unit.volume_) {
            if (grid.volume_units_.size() > budget / blockBytes)
                throw std::runtime_error("Sparse voxel storage exceeds 4 GiB. Try a coarser grid or shorter scan.");
            unit.index_ = index;
            unit.volume_ = std::make_shared<fusion::UniformTSDFVolume>(
                side, n, band, grid.color_type_, index.cast<double>() * side);
        }
        blocks.push_back(unit.volume_.get());
    }
    // Open3D uses the same lens correction for every colored block in a view.
    const auto multiplier = image.color_.HasData() && !preserveNear
        ? o3::geometry::Image::CreateDepthToCameraDistanceMultiplierFloatImage(lens) : nullptr;
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int i = 0; i < int(blocks.size()); ++i) {
        if (multiplier)
            blocks[i]->IntegrateWithDepthToCameraDistanceMultiplier(image, lens, extrinsic, *multiplier);
        else
            integrateForeground(*blocks[i], extrinsic, k, image.depth_,
                                image.color_.HasData() ? image.color_.data_.data() : nullptr);
    }
}

// Measure how far the mesh extends beyond the initial image. A point inside
// the image may still have been occluded or missing in the first depth frame.
struct FirstView {
    int width, height;
    Intrinsics lens;
    Pose3D worldToCamera = Pose3D::Identity();

    bool contains(const Eigen::Vector3d& vertex) const {
        // OBJ looks along -Z. Convert back to ATLAS before applying the pose.
        const Eigen::Vector3d world(vertex.x(), vertex.y(), -vertex.z());
        const Eigen::Vector3d p = worldToCamera * world;
        if (p.z() <= 0) return false;
        const double u = lens.cx + lens.fx * p.x() / p.z();
        const double v = lens.cy - lens.fy * p.y() / p.z();
        // Pixel centers are integers, so the image begins at -0.5.
        return u >= -.5 && u < width-.5 && v >= -.5 && v < height-.5;
    }
};

void writeMesh(std::shared_ptr<o3::geometry::TriangleMesh> mesh, const std::string& output,
               int count, std::size_t minTriangles, const FirstView& first,
               const atlas::StationaryCheck* trial = nullptr) {
    if (mesh->triangles_.empty()) throw std::runtime_error("No depth surfaces found");
    const auto name = std::filesystem::path(output).stem().string();
    if (trial) trial->scoreMesh(name + "_before_cleanup", *mesh);
    const auto [labels, counts, areas] = mesh->ClusterConnectedTriangles();
    if (trial) {
        const auto kept = std::count_if(counts.begin(), counts.end(),
            [minTriangles](auto size) { return size >= minTriangles; });
        std::cout << name << " min_triangles=" << minTriangles << " components="
                  << kept << "/" << counts.size() << '\n';
    }
    std::vector<bool> discard;
    for (int label : labels) discard.push_back(counts[label] < minTriangles);
    mesh->RemoveTrianglesByMask(discard);
    mesh->RemoveUnreferencedVertices();
    if (mesh->triangles_.empty()) throw std::runtime_error("No connected room surfaces");
    if (trial) trial->scoreMesh(name + "_after_pruning", *mesh);
    // Smooth geometry without blurring recorded colors.
    mesh = mesh->FilterSmoothTaubin(4, .5, -.53, o3::geometry::TriangleMesh::FilterScope::Vertex);
    mesh->ComputeVertexNormals();
    mesh->triangle_normals_.clear();
    if (!o3::io::WriteTriangleMesh(output, *mesh, false, false, true, mesh->HasVertexColors(), false))
        throw std::runtime_error("Room mesh export failed");
    std::cout << count << " views, " << mesh->triangles_.size() << " triangles. Extents (m): "
              << (mesh->GetMaxBound()-mesh->GetMinBound()).transpose() << '\n';
    const auto& vertices = mesh->vertices_;
    const auto outside = std::count_if(vertices.begin(), vertices.end(),
        [&](const auto& v) { return !first.contains(v); });
    std::cout << "Vertices outside first camera field of view: " << outside << "/"
              << vertices.size() << " (" << 100. * outside / vertices.size() << "%)\n";
    if (trial) trial->scoreMesh(name, *mesh);
}

enum class FusionMode { Standard, Consensus, PreserveNear, Sparse, Panorama };

struct CheckOptions {
    const atlas::StationaryCheck* trial = nullptr;
    bool compareCleanup = false;
    int truncationCm = 10;
};

struct AdditionalScan {
    std::string path;
    Pose3D toReference = Pose3D::Identity();
};

Pose3D readAlignment(const std::string& path) {
    std::ifstream input(path);
    Eigen::Matrix4d matrix;
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col)
            if (!(input >> matrix(row,col)))
                throw std::runtime_error("Expected a 4x4 alignment matrix from atlas_align");
    std::string extra;
    const auto rotation = matrix.topLeftCorner<3,3>();
    if (input >> extra || !matrix.allFinite() || !rotation.isUnitary(1e-5) ||
        rotation.determinant() < 0 || !matrix.row(3).isApprox(Eigen::RowVector4d(0,0,0,1), 1e-9))
        throw std::runtime_error("Expected a rigid moving-to-reference transform");
    matrix.row(3) = Eigen::RowVector4d(0,0,0,1);
    return Pose3D(matrix);
}

void reconstruct(const std::string& path, const std::string& output, FusionMode mode,
                 bool pivot, bool fine, CheckOptions check = {}, int minDepthCm = 0,
                 const std::vector<AdditionalScan>& additional = {}, int movingMinDepthCm = 0,
                 const std::string& photoFolder = {}) {
    const bool colored = !photoFolder.empty();
    const bool sparse = mode == FusionMode::Sparse;
    const bool consensus = !colored && (mode == FusionMode::Consensus || mode == FusionMode::PreserveNear || sparse);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open room capture");
    in.exceptions(std::ios::badbit | std::ios::failbit);
    char magic[4];
    in.read(magic, 4);
    const std::string format(magic,4);
    if (format != "ATR1" && format != "ATS1") throw std::runtime_error("Invalid room file");
    if (colored && format != "ATR1") throw std::invalid_argument("Expected recorded RGB-D keyframes");
    if (pivot && format == "ATS1") throw std::invalid_argument("The simulated camera changes position");
    const int w = read<std::int32_t>(in), h = read<std::int32_t>(in);
    const double fx = read<double>(in), fy = read<double>(in);
    const double cx = read<double>(in), cy = read<double>(in);
    if (w < 3 || w > 4096 || h < 3 || h > 4096 || !(fx > 0 && fy > 0) ||
        !std::isfinite(fx+fy+cx+cy)) throw std::runtime_error("Invalid room calibration");
    // The shared image buffer, projection and viewer use the reference lens.
    std::vector<std::ifstream> streams;
    std::vector<std::string> paths{path};
    for (const auto& scan : additional) {
        auto& stream = streams.emplace_back(scan.path, std::ios::binary);
        if (!stream) throw std::runtime_error("Cannot open additional room capture");
        for (const auto& previous : paths)
            if (std::filesystem::equivalent(previous, scan.path))
                throw std::invalid_argument("Choose different room recordings for each scan");
        paths.push_back(scan.path);
        stream.exceptions(std::ios::badbit | std::ios::failbit);
        stream.read(magic, 4);
        if (std::string(magic,4) != format || read<std::int32_t>(stream) != w ||
            read<std::int32_t>(stream) != h || read<double>(stream) != fx ||
            read<double>(stream) != fy || read<double>(stream) != cx || read<double>(stream) != cy)
            throw std::invalid_argument("Room captures must use the same format and calibration");
    }
    const int width = consensus ? w/4 : w, height = consensus ? h/4 : h;
    if (width < 3 || height < 3) throw std::runtime_error("Depth image too small");
    Intrinsics k{fx,fy,cx,cy};
    FirstView first{w,h,k};  // Use the original lens even when fusing reduced images.
    std::vector<std::uint16_t> mm(w*h);
    if (minDepthCm)
        std::cout << "Minimum input depth: " << minDepthCm << " cm\n";
    auto readFrame = [&](std::istream& stream, std::optional<std::uint64_t>& last, int minDepthMm) -> Pose3D {
        const auto seq = read<std::uint64_t>(stream);
        if (last && seq <= *last) throw std::runtime_error("Out-of-order room frames");
        last = seq;
        Pose3D pose = Pose3D::Identity();
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c) pose.matrix()(r,c) = read<double>(stream);
        if (!pose.matrix().allFinite() || !pose.linear().isUnitary(1e-5) ||
            pose.linear().determinant() < 0) throw std::runtime_error("Invalid camera pose");
        // A desk pivot approximates rotation around the optical center. Discard
        // estimated translation before both the neighbor checks and TSDF fusion.
        if (pivot) pose.translation().setZero();
        stream.read(reinterpret_cast<char*>(mm.data()), mm.size()*sizeof(mm[0]));
        // Mask the in-memory copy before any patch averages or neighbor checks.
        // Zero means unknown, so a rejected sample cannot create a surface.
        if (minDepthMm) {
            for (auto& depth : mm)
                if (depth < minDepthMm) depth = 0;
        }
        return pose;
    };

    if (mode == FusionMode::Panorama) {
#ifdef ATLAS_WITH_PANORAMA
        std::vector<atlas::PivotView> frames;
        std::optional<std::uint64_t> last;
        constexpr std::size_t maxBytes = 512 * 1024 * 1024;
        while (in.peek() != EOF) {
            if (frames.size() >= 600 || (frames.size()+1)*mm.size()*sizeof(mm[0]) > maxBytes)
                throw std::runtime_error("Use a shorter pivot scan (600 views and 512 MiB maximum)");
            const auto pose = readFrame(in, last, minDepthCm * 10);
            if (frames.empty()) first.worldToCamera = pose.inverse();
            frames.push_back({pose.linear().transpose(), mm});
        }
        if (frames.size() < 3) throw std::runtime_error("Need at least three accepted views");
        auto mesh = atlas::panoramaMesh(frames, w, h, k);
        writeMesh(mesh, output, static_cast<int>(frames.size()), 100, first);
        return;
#else
        throw std::runtime_error("Rebuild atlas_room with OpenCV for --panorama");
#endif
    }
    if (consensus) k = atlas::reducedLens(k);
    const o3::camera::PinholeCameraIntrinsic lens(width,height,k.fx,k.fy,k.cx,k.cy);
    o3::geometry::RGBDImage image;
    image.depth_.Prepare(width,height,1,sizeof(float));
#ifdef ATLAS_WITH_RGBD
    std::optional<atlas::KeyframePhotos> photos;
    if (colored) {
        photos.emplace(photoFolder);
        image.color_.Prepare(width, height, 3, 1);
    }
#endif
    // Express both grid spacings relative to the original 8 m cube so mesh
    // cleanup keeps the same approximate minimum area in every mode.
    constexpr int defaultResolution = 256;
    const int resolution = (sparse || colored) ? (fine ? 800 : 400) : (fine ? 400 : defaultResolution);
    const double truncationMeters = colored ? .06 : check.truncationCm / 100.0;
    std::unique_ptr<fusion::UniformTSDFVolume> volume;
    std::unique_ptr<fusion::ScalableTSDFVolume> grid;
    auto reportStorage = [](std::size_t cells) {
        constexpr auto bytesPerCell = sizeof(o3::geometry::TSDFVoxel);
        std::cout << "TSDF voxel storage: " << cells << " x " << bytesPerCell
                  << " bytes = " << cells * bytesPerCell / (1024. * 1024.) << " MiB\n";
    };
    if (sparse || colored) {
        const auto type = colored ? fusion::TSDFVolumeColorType::RGB8 : fusion::TSDFVolumeColorType::NoColor;
        grid = std::make_unique<fusion::ScalableTSDFVolume>(8. / resolution, truncationMeters, type, 16);
        std::cout << "Sparse TSDF grid: 16 per block axis, ";
    } else {
        volume = std::make_unique<fusion::UniformTSDFVolume>(
            8., resolution, truncationMeters, fusion::TSDFVolumeColorType::NoColor, Eigen::Vector3d(-4,-4,-4));
        std::cout << "TSDF grid: " << resolution << " per axis, ";
    }
    std::cout << 800. / resolution << " cm voxels, " << 100 * truncationMeters << " cm truncation\n";
    if (volume) reportStorage(volume->voxels_.size());
    int count = 0;
    std::uint64_t raw = 0, fused = 0;
    auto integrate = [&](const Pose3D& pose) {
        const auto* depth = image.depth_.PointerAs<float>();
        fused += std::count_if(depth, depth+width*height, [](float z) { return z > 0; });
        // Open3D expects world-to-camera with Y down. OBJ uses negative Z forward.
        Eigen::Matrix4d extrinsic = pose.inverse().matrix();
        extrinsic.row(1) *= -1;
        extrinsic.col(2) *= -1;
        if (grid)
            integrateSparse(*grid, extrinsic, k, lens, image, mode == FusionMode::PreserveNear);
        else if (mode == FusionMode::PreserveNear)
            integrateForeground(*volume, extrinsic, k, image.depth_);
        else
            volume->Integrate(image, lens, extrinsic);
        if (++count % 20 == 0) std::cout << "Fused " << count << " views" << std::endl;
    };

    // Share the volume, but start a fresh sequence and consensus window for
    // each recording. The two scans are not consecutive camera frames.
    auto fuseScan = [&](std::istream& stream, const Pose3D& toReference, int cutoffCm) {
        const int start = count;
        const auto previousFused = fused;
        std::optional<std::uint64_t> last;
        std::deque<atlas::DepthView> views;
        constexpr int radius = 6;
        int next = 0;
        auto integrateNext = [&] {
            atlas::confirmDepth(views, next, width, height, k, image.depth_.PointerAs<float>());
            integrate(toReference * views[next].pose);
            if (next == radius) views.pop_front();
            else ++next;
        };
        while (stream.peek() != EOF) {
            const auto pose = readFrame(stream, last, cutoffCm * 10);
            if (count == 0 && views.empty()) first.worldToCamera = pose.inverse();
            raw += std::count_if(mm.begin(), mm.end(), [](int z) { return z >= 250 && z <= 4000; });
            if (consensus) {
                views.push_back({pose, atlas::patchDepth(mm,w,h)});
                if (int(views.size()) > next+radius) integrateNext();
            } else {
                filterDepth(mm, image.depth_);
#ifdef ATLAS_WITH_RGBD
                if (photos) {
                    atlas::fillSmallGaps(image.depth_.PointerAs<float>(), width, height);
                    // Write RGB directly into Open3D's image. OpenCV loads BGR.
                    const auto bgr = photos->next(count, *last, width, height);
                    cv::Mat rgb(height, width, CV_8UC3, image.color_.data_.data());
                    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
                }
#endif
                integrate(toReference * pose);
            }
        }
        while (next < int(views.size())) integrateNext();
        if (count - start < 3) throw std::runtime_error("Need at least three accepted views per scan");
        if (!additional.empty() && fused == previousFused)
            throw std::runtime_error("A room capture has no usable depth after filtering");
    };
    fuseScan(in, Pose3D::Identity(), minDepthCm);
#ifdef ATLAS_WITH_RGBD
    if (photos) photos->finish();
#endif
    // Every alignment maps directly into the first scan's coordinate system.
    for (std::size_t i = 0; i < additional.size(); ++i) {
        const int cutoff = movingMinDepthCm ? movingMinDepthCm : minDepthCm;
        std::cout << "Additional scan minimum depth: " << cutoff << " cm\n";
        fuseScan(streams[i], additional[i].toReference, cutoff);
    }
    std::cout << "In-range pixels: " << 100.*raw/count/w/h << "%, fusion grid: "
              << width << "x" << height << ", valid cells: " << 100.*fused/count/width/height << "%\n";
    if (grid) {
        const int n = grid->volume_unit_resolution_;
        std::cout << "Allocated blocks: " << grid->volume_units_.size() << '\n';
        reportStorage(grid->volume_units_.size() * n * n * n);
    }
    auto mesh = grid ? grid->ExtractTriangleMesh() : volume->ExtractTriangleMesh();
    if (colored && !mesh->HasVertexColors()) throw std::runtime_error("No colored surfaces found");
    // A fixed surface area produces roughly scale^2 times as many triangles.
    const double scale = double(resolution) / defaultResolution;
    const auto minTriangles = static_cast<std::size_t>(std::lround((colored ? 10 : 80) * scale * scale));
    if (check.compareCleanup) {
        const std::filesystem::path base(output);
        for (const int limit : {0, 20, 80}) {
            // Pruning mutates the mesh. Each trial needs the same original triangles.
            auto copy = std::make_shared<o3::geometry::TriangleMesh>(*mesh);
            const auto file = base.stem().string() + "_min" + std::to_string(limit) + ".obj";
            writeMesh(copy, (base.parent_path()/file).string(), count, limit, first, check.trial);
        }
    }
    writeMesh(mesh, output, count, minTriangles, first, check.trial);
}
}

int main(int argc, char** argv) try {
    FusionMode mode = FusionMode::Standard;
    const char* usage = "Usage: atlas_room scan.room model.obj [--consensus|--preserve-near|--sparse|--panorama|--rgb KEYFRAME_DIRECTORY [--preserve-near]] [--pivot] [--fine] [--min-depth-cm N] [--add-scan moving.room alignment.txt]... [--moving-min-depth-cm N] | --demo scan.room | --stationary-check clip.atlas new_folder [--compare-cleanup|--compare-truncation]";
    if (argc >= 2 && std::string(argv[1]) == "--stationary-check") {
        const bool compareCleanup = argc == 5 && std::string(argv[4]) == "--compare-cleanup";
        const bool compareTruncation = argc == 5 && std::string(argv[4]) == "--compare-truncation";
        if (argc != 4 && !compareCleanup && !compareTruncation) throw std::invalid_argument(usage);
        const std::filesystem::path folder(argv[3]);
        const auto trial = atlas::prepareStationaryCheck(argv[2], folder);
        trial.scoreMedian();
        for (const std::string name : {"fixed", "icp"}) {
            const auto scan = (folder/(name+".room")).string();
            reconstruct(scan, (folder/(name+".obj")).string(),
                        FusionMode::PreserveNear, false, true, {&trial, compareCleanup});
            if (compareTruncation) {
                // Reuse the saved poses. Build one fresh volume at a time.
                for (const int cm : {4, 6, 14}) {
                    const auto file = name + "_trunc" + std::to_string(cm) + "cm.obj";
                    reconstruct(scan, (folder/file).string(),
                                FusionMode::PreserveNear, false, true, {&trial, false, cm});
                }
            }
        }
        return 0;
    }
    if (argc < 3 || (std::string(argv[1]) == "--demo" && argc != 3))
        throw std::invalid_argument(usage);
    bool pivot = false;
    bool fine = false;
    std::string photoFolder;
    std::vector<AdditionalScan> additional;
    int minDepthCm = 0, movingMinDepthCm = 0;
    for (int i = 3; i < argc; ++i) {
        const std::string flag(argv[i]);
        if (flag == "--pivot" && !pivot) pivot = true;
        else if (flag == "--fine" && !fine) fine = true;
#ifdef ATLAS_WITH_RGBD
        else if (flag == "--rgb" && photoFolder.empty() && i+1 < argc && *argv[i+1])
            photoFolder = argv[++i];
#endif
        else if (flag == "--add-scan" && i + 2 < argc) {
            additional.push_back({argv[i+1], readAlignment(argv[i+2])});
            i += 2;
        }
        else if ((flag == "--min-depth-cm" || flag == "--moving-min-depth-cm") && i+1 < argc) {
            int& cutoff = flag == "--min-depth-cm" ? minDepthCm : movingMinDepthCm;
            if (cutoff) throw std::invalid_argument(usage);
            const std::string value(argv[++i]);
            const char* end = value.data() + value.size();
            const auto result = std::from_chars(value.data(), end, cutoff);
            if (result.ec != std::errc{} || result.ptr != end || cutoff < 25 || cutoff > 400)
                throw std::invalid_argument(flag + " requires an integer from 25 to 400");
        }
        else if (flag == "--panorama" && mode == FusionMode::Standard) mode = FusionMode::Panorama;
        else if (flag == "--consensus" && mode == FusionMode::Standard) mode = FusionMode::Consensus;
        else if (flag == "--sparse" && mode == FusionMode::Standard) mode = FusionMode::Sparse;
        else if (flag == "--preserve-near" && mode == FusionMode::Standard) mode = FusionMode::PreserveNear;
        else throw std::invalid_argument(usage);
    }
    if (!photoFolder.empty() && ((mode != FusionMode::Standard && mode != FusionMode::PreserveNear)
                                 || pivot || !additional.empty()))
        throw std::invalid_argument("Use --rgb with a single keyframe scan and its full poses");
    if (movingMinDepthCm && additional.empty())
        throw std::invalid_argument("--moving-min-depth-cm requires --add-scan");
    if (mode == FusionMode::Panorama && !additional.empty())
        throw std::invalid_argument("--add-scan requires TSDF fusion");
    if (mode == FusionMode::Panorama && (!pivot || fine))
        throw std::invalid_argument("Use --panorama with --pivot and without --fine");
    if (std::string(argv[1]) == "--demo") simulate(argv[2]);
    else {
        const std::filesystem::path out(argv[2]);
        if (out.extension() != ".obj" || std::filesystem::exists(out))
            throw std::invalid_argument("Choose a new .obj path");
        reconstruct(argv[1],argv[2],mode,pivot,fine,{},minDepthCm,additional,movingMinDepthCm,photoFolder);
    }
} catch (const std::ios_base::failure&) {
    std::cerr << "Incomplete room capture or I/O error\n";
    return 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
