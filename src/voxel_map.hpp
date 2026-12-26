#pragma once
#include "tracker3d.hpp"
#include <array>
#include <memory_resource>
#include <unordered_map>
#include <string>

namespace atlas {
// Count the actual allocations requested by the hash table, including buckets.
class MapMemory final : public std::pmr::memory_resource {
public:
    std::size_t current = 0, peak = 0;
private:
    void* do_allocate(std::size_t bytes, std::size_t alignment) override;
    void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override;
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this == &other;
    }
};

class VoxelMap {
public:
    explicit VoxelMap(double meters, double maxDepthMeters = 0, int minFrames = 1, int confirmWindow = 0);
    VoxelMap(const VoxelMap&) = delete;
    VoxelMap& operator=(const VoxelMap&) = delete;
    void integrate(const Estimate& result, const Cloud& scan);
    void save(const std::string& path) const;
    std::size_t size() const { return visible; }
    std::uint64_t samples() const { return observations; }
    const MapMemory& memory() const { return usage; }

    template<class Visit>
    void forEachPoint(Visit visit) const {
        for (const auto& entry : cells)
            if (entry.second.frameCount >= threshold) visit(entry.second.mean);
    }

private:
    using Key = std::array<int, 3>;
    struct Hash { std::size_t operator()(const Key& key) const noexcept; };
    struct Cell {
        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        std::uint64_t count = 0;
        std::uint64_t frameCount = 0;
        std::uint64_t lastFrame = 0;
        std::uint64_t recentHits = 0; // Bit zero is the most recent sighting.
    };
    double width;
    double maxDepth; // Camera forward depth in meters. Zero disables clipping.
    std::uint64_t threshold;
    std::uint64_t windowMask = 0; // Zero selects lifetime confirmation.
    std::uint64_t currentFrame = 0;
    std::size_t visible = 0;
    std::uint64_t observations = 0;
    MapMemory usage;  // Must outlive the container that allocates from it.
    std::pmr::unordered_map<Key, Cell, Hash> cells;
};
}
