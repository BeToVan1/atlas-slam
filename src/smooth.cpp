#include <open3d/geometry/TriangleMesh.h>
#include <open3d/io/TriangleMeshIO.h>
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Mesh = open3d::geometry::TriangleMesh;

void smoothRoom(Mesh& mesh) {
    // Edges with only one triangle border missing data. Pin those and any
    // non-manifold junctions, then soften the transition one vertex inward.
    mesh.ComputeAdjacencyList();
    const auto edges = mesh.GetNonManifoldEdges(false);
    std::vector<double> weights(mesh.vertices_.size(), 1.);
    for (const auto& edge : edges)
        weights[edge[0]] = weights[edge[1]] = 0.;
    for (const auto& edge : edges)
        for (int end : {edge[0], edge[1]})
            for (int neighbor : mesh.adjacency_list_[end])
                weights[neighbor] = std::min(weights[neighbor], .45);

    // These settings were compared on 1 cm room meshes. Blend the proposed
    // displacement into the original positions without changing connectivity.
    const auto filtered = mesh.FilterSmoothLaplacian(15, .5);
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const auto delta = filtered->vertices_[i] - mesh.vertices_[i];
        mesh.vertices_[i] += weights[i] * delta;
    }

    // Recalculate lighting from the adjusted geometry. Only use the normals
    // from this pass, since a normal-only filter need not return positions.
    mesh.ComputeVertexNormals();
    auto shading = mesh.FilterSmoothLaplacian(3, .5, Mesh::FilterScope::Normal);
    mesh.vertex_normals_.swap(shading->vertex_normals_);
    mesh.NormalizeNormals();
    mesh.triangle_normals_.clear();
    std::cout << std::count(weights.begin(), weights.end(), 0.) << " fixed vertices, "
              << mesh.vertices_.size() << " total, " << mesh.triangles_.size() << " triangles\n";
}
}

int main(int argc, char** argv) try {
    if (argc != 3 || std::filesystem::path(argv[1]).extension() != ".obj" ||
        std::filesystem::path(argv[2]).extension() != ".obj")
        throw std::invalid_argument("Usage: atlas_smooth room.obj new_room.obj");
    if (std::filesystem::exists(argv[2]))
        throw std::invalid_argument("Choose a new output path");
    Mesh mesh;
    if (!open3d::io::ReadTriangleMesh(argv[1], mesh) || mesh.triangles_.empty())
        throw std::runtime_error("Expected an ATLAS room mesh with triangles");
    for (const auto& point : mesh.vertices_)
        if (!point.allFinite()) throw std::runtime_error("Invalid vertex");
    smoothRoom(mesh);
    if (!open3d::io::WriteTriangleMesh(argv[2], mesh, false, false, true, false, false))
        throw std::runtime_error("Could not write the smoothed mesh");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
