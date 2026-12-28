#pragma once
#include "camera.hpp"
#include <filesystem>
#include <string>

namespace open3d::geometry { class TriangleMesh; }

namespace atlas {
struct StationaryCheck {
    std::vector<DepthFrame> training, heldOut;
    void scoreMedian() const;
    void scoreMesh(const std::string& name, const open3d::geometry::TriangleMesh& mesh) const;
};

StationaryCheck prepareStationaryCheck(const std::string& clip, const std::filesystem::path& folder);
}
