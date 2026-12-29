#include "geometry3d.hpp"
#include <open3d/geometry/TriangleMesh.h>
#include <open3d/io/TriangleMeshIO.h>
#include <open3d/pipelines/registration/Registration.h>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
namespace reg = open3d::pipelines::registration;

atlas::Cloud loadScan(const std::string& path) {
    open3d::geometry::TriangleMesh mesh;
    if (!open3d::io::ReadTriangleMesh(path, mesh) || mesh.triangles_.empty())
        throw std::runtime_error("Cannot read a room mesh from " + path);
    // Undo the OBJ export convention. ATLAS poses use positive Z forward.
    for (auto& point : mesh.vertices_) {
        if (!point.allFinite()) throw std::runtime_error("Invalid room vertex");
        point.z() = -point.z();
    }
    atlas::Cloud cloud;
    cloud.points_.swap(mesh.vertices_);
    return cloud;
}

double number(const std::string& text) {
    double value;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(value))
        throw std::invalid_argument("Expected finite X Y Z in meters and yaw in degrees");
    return value;
}

Eigen::Matrix4d compare(const atlas::Cloud& reference, const atlas::Cloud& moving,
                        const Eigen::Matrix4d& guess) {
    // Match broad shapes first, then refine with smaller voxels and a tighter
    // search radius. Both stages estimate one transform for the entire scan.
    const auto coarse = reg::RegistrationICP(
        *moving.VoxelDownSample(.08), *reference.VoxelDownSample(.08), .25, guess,
        reg::TransformationEstimationPointToPoint(), reg::ICPConvergenceCriteria(1e-6, 1e-6, 50));
    if (coarse.correspondence_set_.size() < 3)
        throw std::runtime_error("Too few coarse matches. Check the starting guess.");
    const auto source = moving.VoxelDownSample(.03);
    const auto target = reference.VoxelDownSample(.03);
    const auto fine = reg::RegistrationICP(*source, *target, .08, coarse.transformation_);

    // Score both poses with exactly the same points and distance threshold.
    const auto before = reg::EvaluateRegistration(*source, *target, .05, guess);
    const auto after = reg::EvaluateRegistration(*source, *target, .05, fine.transformation_);
    if (after.correspondence_set_.size() < 3)
        throw std::runtime_error("Too few matches within 5 cm to report an alignment.");
    std::cout << std::fixed << std::setprecision(2)
              << "Moving points within 5 cm of reference: " << before.fitness_ * 100
              << "% -> " << after.fitness_ * 100 << "% (" << after.correspondence_set_.size()
              << "/" << source->points_.size() << ")\n"
              << "Matched-point RMSE: " << after.inlier_rmse_ * 100 << " cm\n"
              << "Candidate moving-to-reference transform (ATLAS, meters):\n"
              << std::setprecision(9) << fine.transformation_ << '\n';
    return fine.transformation_;
}
}

int main(int argc, char** argv) try {
    const char* usage = "Usage: atlas_align reference.obj moving.obj [--guess X Y Z yawDegrees] [--save-transform alignment.txt]";
    if (argc < 3) throw std::invalid_argument(usage);
    auto guess = atlas::Pose3D::Identity();
    bool haveGuess = false;
    std::filesystem::path output;
    for (int i = 3; i < argc; ++i) {
        const std::string flag(argv[i]);
        if (flag == "--guess" && !haveGuess && i+4 < argc) {
            guess = atlas::cameraPose({number(argv[i+1]), number(argv[i+2]), number(argv[i+3])},
                                      number(argv[i+4]), 0, 0);
            haveGuess = true;
            i += 4;
        } else if (flag == "--save-transform" && output.empty() && i+1 < argc) {
            output = argv[++i];
            if (output.extension() != ".txt" || std::filesystem::exists(output))
                throw std::invalid_argument("Choose a new .txt path for the transform");
        } else throw std::invalid_argument(usage);
    }
    const auto transform = compare(loadScan(argv[1]), loadScan(argv[2]), guess.matrix());
    if (!output.empty()) {
        std::ofstream file(output);
        file << std::setprecision(17) << transform << '\n';
        file.close();
        if (!file) throw std::runtime_error("Could not write alignment matrix");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
