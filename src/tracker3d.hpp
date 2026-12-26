#pragma once
#include "geometry3d.hpp"
#include <memory>
#include <string_view>

namespace open3d::geometry { class KDTreeFlann; }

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
    std::string_view rejection{};  // Empty on success. Reasons are static literals.
    bool rotationLocked = false;  // Accepted with all three gyro axes constrained.
    bool accepted() const {
        return state == TrackingState::Tracking || state == TrackingState::Assisted ||
               state == TrackingState::Recovered;
    }
};

enum class YawMode { InitialGuess, Fixed };
enum class ReferenceMode { PreviousFrame, Keyframe };

struct TrackerTiming {
    double cloudMs = 0, voxelMs = 0, normalsMs = 0, coarseMs = 0, fineMs = 0;
};

class Tracker3D {
public:
    // Zero keeps the original full-resolution ICP path.
    explicit Tracker3D(double icpVoxelMeters = 0, YawMode mode = YawMode::InitialGuess,
                       ReferenceMode referenceMode = ReferenceMode::PreviousFrame,
                       double minimumCoverage = .40);
    // Optional right-positive turn since the preceding update, in radians.
    Estimate update(const DepthFrame& frame, std::optional<double> gyroYawRadians = std::nullopt);
    // Current camera to preceding camera, already expressed in ATLAS axes.
    Estimate updateWithRotation(const DepthFrame& frame,
                                const std::optional<Eigen::Quaterniond>& rotation);
    const TrackerTiming& timingTotals() const { return totals; }
    // Borrow the last accepted local scan until the next update.
    const Cloud& lastScan() const { return fullScan; }
    std::optional<std::uint64_t> referenceSequence() const { return referenceId; }
    std::size_t trackingPoints() const { return reference().points_.size(); }

private:
    Estimate track(const DepthFrame& frame, std::optional<double> gyroYawRadians,
                   const Eigen::Quaterniond* rotation, bool fullRotation);
    Estimate reject(std::string_view reason);
    TrackerTiming totals;
    int misses = 0;
    double voxelMeters;
    double minimumCoverage;
    YawMode yawMode;
    ReferenceMode referenceMode;
    std::optional<std::uint64_t> referenceId;
    Pose3D referencePose = Pose3D::Identity();
    Pose3D relative = Pose3D::Identity();  // Last accepted camera to reference.
    std::optional<double> yawSinceReference = 0;
    Cloud fullScan;
    std::shared_ptr<Cloud> referenceScan;
    std::shared_ptr<const open3d::geometry::KDTreeFlann> referenceIndex;
    const Cloud& reference() const { return referenceScan ? *referenceScan : fullScan; }
    bool haveMotion = false;
    int assistedSteps = 0;
    Pose3D pose = Pose3D::Identity();
    Pose3D motion = Pose3D::Identity();
};
}
