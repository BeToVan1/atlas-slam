#include "voxel_map.hpp"
#include <algorithm>
#include <bitset>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

namespace atlas {
void* MapMemory::do_allocate(std::size_t bytes, std::size_t alignment) {
    void* p = std::pmr::new_delete_resource()->allocate(bytes, alignment);
    current += bytes;
    peak = std::max(peak, current);
    return p;
}

void MapMemory::do_deallocate(void* p, std::size_t bytes, std::size_t alignment) {
    current -= bytes;
    std::pmr::new_delete_resource()->deallocate(p, bytes, alignment);
}

VoxelMap::VoxelMap(double meters, double maxDepthMeters, int minFrames, int confirmWindow)
    : width(meters), maxDepth(maxDepthMeters), threshold(minFrames), cells(&usage) {
    if (minFrames < 1) throw std::invalid_argument("Minimum frame count must be positive");
    if (confirmWindow < 0 || confirmWindow > 64 || (confirmWindow && confirmWindow < minFrames))
        throw std::invalid_argument("Confirmation window must cover the threshold and be at most 64 frames");
    if (confirmWindow) windowMask = ~std::uint64_t{0} >> (64 - confirmWindow);
    if (!std::isfinite(maxDepth) || maxDepth < 0)
        throw std::invalid_argument("Map depth limit must be finite and nonnegative");
    if (!std::isfinite(width) || width <= 0)
        throw std::invalid_argument("Voxel width must be finite and positive");
}

std::size_t VoxelMap::Hash::operator()(const Key& key) const noexcept {
    std::size_t hash = 0;
    for (int index : key)
        hash ^= std::hash<int>{}(index) + 0x9e3779b9u + (hash << 6) + (hash >> 2);
    return hash;
}

void VoxelMap::integrate(const Estimate& result, const Cloud& scan) {
    if (!result.accepted()) return; // lastScan() still contains the previous scan.
    // One integration per accepted frame. Reserve zero for never observed.
    ++currentFrame;
    for (const auto& point : scan.points_) {
        // Limit each observation in camera coordinates so the map can grow as we walk.
        if (maxDepth > 0 && point.z() > maxDepth) continue;
        const Eigen::Vector3d world = result.pose * point;
        if (!world.allFinite()) continue;
        Key key;
        for (int axis = 0; axis < 3; ++axis) {
            const double index = std::floor(world[axis] / width);
            if (index < std::numeric_limits<int>::min() || index > std::numeric_limits<int>::max())
                throw std::out_of_range("Point outside voxel index range");
            key[axis] = static_cast<int>(index);
        }
        auto& cell = cells[key];
        // Confirm once. Looking away must not erase an established surface.
        if (cell.frameCount < threshold && cell.lastFrame != currentFrame) {
            if (windowMask) {
                // Advance only when seen again. Missing accepted frames add zero bits.
                const auto gap = currentFrame - cell.lastFrame;
                const auto history = gap >= 64 ? 0 : cell.recentHits << gap;
                cell.recentHits = (history | 1) & windowMask;
                cell.frameCount = std::bitset<64>(cell.recentHits).count();
            } else {
                ++cell.frameCount;
            }
            cell.lastFrame = currentFrame;
            if (cell.frameCount == threshold) ++visible;
        }
        ++cell.count;
        cell.mean += (world - cell.mean) / static_cast<double>(cell.count);
        ++observations;
    }
}

void VoxelMap::save(const std::string& path) const {
    if (visible == 0) throw std::runtime_error("No accepted points to export");
    if (std::filesystem::exists(path)) throw std::runtime_error("Output already exists: " + path);
    // Stream centroids directly to disk without building another full cloud.
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << "ply\nformat ascii 1.0\ncomment ATLAS coordinates in meters\nelement vertex "
        << size() << "\nproperty double x\nproperty double y\nproperty double z\nend_header\n"
        << std::setprecision(17);
    forEachPoint([&](const Eigen::Vector3d& p) {
        out << p.x() << ' ' << p.y() << ' ' << p.z() << '\n';
    });
    out.close();
}
}
