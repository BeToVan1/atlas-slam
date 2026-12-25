#pragma once
#include "geometry3d.hpp"
#include <memory>

namespace atlas {
// Numeric values are part of the ATV2 viewer protocol and trajectory CSV.
enum class TrackingState : std::uint8_t {
    Tracking = 0, Assisted = 1, Uncertain = 2, Lost = 3, Recovered = 4,
    RestartRequired = 5, Waiting = 6
};

struct Estimate {
    Pose3D pose;  // Current camera to first camera.
    double overlap;
    double rmse;  // Distance between matched points in meters.
    TrackingState state = TrackingState::Tracking;
    bool accepted() const {
        return state == TrackingState::Tracking || state == TrackingState::Assisted ||
               state == TrackingState::Recovered;
    }
};

enum class YawMode { InitialGuess, Fixed };

class Tracker3D {
public:
    // Zero keeps the original full-resolution ICP path.
    explicit Tracker3D(double icpVoxelMeters = 0, YawMode mode = YawMode::InitialGuess);
    // Optional right-positive turn since the preceding update, in radians.
    Estimate update(const DepthFrame& frame, std::optional<double> gyroYawRadians = std::nullopt);
    // Borrow the last accepted local scan until the next update.
    const Cloud& lastScan() const { return fullScan; }
    std::size_t trackingPoints() const { return reference().points_.size(); }

private:
    Estimate reject();
    int misses = 0;
    double voxelMeters;
    YawMode yawMode;
    Cloud fullScan;
    std::shared_ptr<Cloud> reducedScan;
    const Cloud& reference() const { return reducedScan ? *reducedScan : fullScan; }
    bool haveMotion = false;
    int assistedSteps = 0;
    Pose3D pose = Pose3D::Identity();
    Pose3D motion = Pose3D::Identity();
};
}
