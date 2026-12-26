#include "tracker3d.hpp"
#include "fixed_yaw.hpp"
#include <open3d/pipelines/registration/Registration.h>
#include <open3d/pipelines/registration/RobustKernel.h>
#include <open3d/pipelines/registration/TransformationEstimation.h>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <memory>
#include <utility>
#include <stdexcept>

namespace atlas {
namespace reg = open3d::pipelines::registration;

// Local ICP cannot tell similar rooms apart after a prolonged interruption.
constexpr int maxMisses = 5;

Tracker3D::Tracker3D(double icpVoxelMeters, YawMode mode, ReferenceMode referenceMode,
                     double minimumCoverage)
    : voxelMeters(icpVoxelMeters), minimumCoverage(minimumCoverage), yawMode(mode), referenceMode(referenceMode) {
    if (!(minimumCoverage > 0 && minimumCoverage <= 1))
        throw std::invalid_argument("Minimum depth coverage must be in (0, 1].");
    if (!std::isfinite(voxelMeters) || voxelMeters < 0)
        throw std::invalid_argument("Invalid ICP voxel width");
}

Estimate Tracker3D::reject(std::string_view reason) {
    // Keep the last trusted reference and pose. Drop stale velocity.
    motion.setIdentity();
    haveMotion = false;
    assistedSteps = 0;
    if (fullScan.IsEmpty()) return {pose, 0, 0, TrackingState::Waiting, reason};
    ++misses;
    if (misses >= maxMisses) return {pose, 0, 0, TrackingState::RestartRequired, reason};
    return {pose, 0, 0, misses == 1 ? TrackingState::Uncertain : TrackingState::Lost, reason};
}

// With orientation fixed, the derivative of each plane error with respect
// to translation is just the matched surface normal. Solve for XYZ only.
static reg::RegistrationResult translationICP(const Cloud& source, const Cloud& target,
                                               double distance, const Eigen::Matrix4d& seed,
                                               const reg::RobustKernel& kernel) {
    Pose3D step(seed);
    auto fit = reg::EvaluateRegistration(source, target, distance, seed);
    for (int iteration = 0; iteration < 30; ++iteration) {
        if (fit.correspondence_set_.size() < 3) return {};
        Eigen::Matrix3d system = Eigen::Matrix3d::Zero();
        Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
        for (const auto& match : fit.correspondence_set_) {
            const auto& normal = target.normals_[match[1]];
            const double error = normal.dot(step * source.points_[match[0]] - target.points_[match[1]]);
            const double weight = kernel.Weight(error);
            system.noalias() += weight * normal * normal.transpose();
            rhs.noalias() -= weight * error * normal;
        }
        system.diagonal().array() += 1e-9 * system.trace();
        const Eigen::Vector3d delta = system.ldlt().solve(rhs);
        if (!delta.allFinite()) return {};
        step.translation() += delta;
        auto next = reg::EvaluateRegistration(source, target, distance, step.matrix());
        if (std::abs(next.fitness_ - fit.fitness_) < 1e-6 &&
            std::abs(next.inlier_rmse_ - fit.inlier_rmse_) < 1e-6) return next;
        fit = std::move(next);
    }
    return fit;
}

Estimate Tracker3D::update(const DepthFrame& frame, std::optional<double> gyroYawRadians) {
    return track(frame, gyroYawRadians, nullptr, false);
}

Estimate Tracker3D::updateWithRotation(const DepthFrame& frame,
                                       const std::optional<Eigen::Quaterniond>& rotation) {
    return track(frame, std::nullopt, rotation ? &*rotation : nullptr, true);
}

Estimate Tracker3D::track(const DepthFrame& frame, std::optional<double> gyroYawRadians,
                          const Eigen::Quaterniond* rotation, bool fullRotation) {
    if (misses >= maxMisses) return {pose, 0, 0, TrackingState::RestartRequired, "restart_required"};
    const bool recovering = misses > 0;
    Cloud full = localCloud(frame);
    // Sensor coverage must be checked before merging valid points.
    if (full.points_.size() < 100 || full.points_.size() < minimumCoverage * frame.meters.size())
        return reject("depth_coverage");
    auto reduced = voxelMeters > 0 ? full.VoxelDownSample(voxelMeters) : nullptr;
    Cloud& current = reduced ? *reduced : full;
    if (current.points_.size() < 100) return reject("too_few_voxel_points");

    const Cloud& previous = reference();
    const bool keyframes = referenceMode == ReferenceMode::Keyframe;
    auto keepScan = [&](bool promote) {
        // Mapping always needs the latest scan. ICP may keep using an older scan.
        fullScan = std::move(full);
        if (!promote) return;
        referenceScan = std::move(reduced);
        if (keyframes && !referenceScan) referenceScan = std::make_shared<Cloud>(fullScan);
        referencePose = pose;
        referenceId = frame.sequence;
        relative.setIdentity();
        yawSinceReference = 0;
    };
    current.EstimateNormals(open3d::geometry::KDTreeSearchParamKNN(12));
    if (previous.IsEmpty()) {
        // A single wall cannot establish a useful reference for point-to-plane ICP.
        Eigen::Matrix3d support = Eigen::Matrix3d::Zero();
        for (const auto& n : current.normals_) support += n * n.transpose();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> axes(support / current.normals_.size());
        if (axes.info() != Eigen::Success || axes.eigenvalues()[0] < .01) return reject("initial_geometry");
        keepScan(true);
        return {pose, 1, 0};
    }

    // The last relative motion predicts the next step. Start with a wide
    // correspondence search, then refine using only closer neighbors.
    const reg::TransformationEstimationPointToPlane plane(
        std::make_shared<reg::HuberLoss>(.025));
    // After a rejection, a single interval no longer covers the distance to the reference.
    const Pose3D predicted = keyframes ? relative * motion : motion;
    // A partial sum cannot describe the turn from the retained reference.
    if (gyroYawRadians && yawSinceReference) *gyroYawRadians += *yawSinceReference;
    else gyroYawRadians.reset();
    Pose3D initial = recovering ? predicted : gyroInitialGuess(predicted, gyroYawRadians);
    const bool locked = rotation && !recovering && std::abs(rotation->squaredNorm() - 1.) < 1e-6;
    // relative already includes the accepted turns since the last keyframe.
    // predicted also contains a forecast of this turn, so replace its rotation.
    if (locked) initial.linear() = relative.linear() * rotation->normalized().toRotationMatrix();
    const bool fixed = yawMode == YawMode::Fixed && !recovering &&
                       gyroYawRadians && std::isfinite(*gyroYawRadians);
    auto align = [&](double distance, const Eigen::Matrix4d& seed) {
        if (locked)
            return translationICP(current, previous, distance, seed, *plane.kernel_);
        if (fixed)
            return fixedYawICP(current, previous, distance, seed, *gyroYawRadians, *plane.kernel_);
        return reg::RegistrationICP(current, previous, distance, seed, plane);
    };
    const auto coarse = align(.35, initial.matrix());
    if (!coarse.transformation_.allFinite()) return reject("invalid_coarse_fit");
    auto fine = align(.10, coarse.transformation_);
    if (!fine.transformation_.allFinite() || fine.correspondence_set_.empty() || fine.fitness_ < (recovering ? .60 : .45) ||
        !std::isfinite(fine.inlier_rmse_) || fine.inlier_rmse_ > .075)
        return reject("fine_fit");

    // ICP maps current points into the reference camera's coordinate system.
    // Point-to-plane distances barely change for motion parallel to every
    // matched surface. Measure support along each translation direction.
    Eigen::Matrix3d support = Eigen::Matrix3d::Zero();
    for (const auto& pair : fine.correspondence_set_) {
        const auto& n = previous.normals_[pair[1]];
        support += n * n.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> axes(support / fine.correspondence_set_.size());
    Pose3D step(fine.transformation_);
    if (axes.info() != Eigen::Success || axes.eigenvalues()[1] < .01)
        return reject("weak_geometry");
    const bool assisted = axes.eigenvalues()[0] < .01;
    if (assisted) {
        if (!haveMotion || assistedSteps >= 2)
            return reject("motion_support");
        const Eigen::Vector3d weak = axes.eigenvectors().col(0);
        step.translation() += weak * weak.dot(predicted.translation() - step.translation());
        fine = reg::EvaluateRegistration(current, previous, .10, step.matrix());
        if (fine.fitness_ < .45 || !std::isfinite(fine.inlier_rmse_) || fine.inlier_rmse_ > .075)
            return reject("assisted_fit");
    }
    // ICP gives current-to-reference. Only the change since the last accepted
    // frame should be used as velocity or for the recovery distance check.
    const Pose3D increment = keyframes ? relative.inverse() * step : step;
    // A match across a gap must be local, independently constrained and
    // supported in both directions, even when a small occluder fits a wall.
    if (recovering) {
        if (increment.translation().norm() > .65 ||
            Eigen::AngleAxisd(increment.linear()).angle() > 32 * std::acos(-1.) / 180.)
            return reject("recovery_motion");
        const auto reverse = reg::EvaluateRegistration(previous, current, .10, step.inverse().matrix());
        if (reverse.fitness_ < .60) return reject("reverse_overlap");
    }
    misses = 0;
    assistedSteps = assisted ? assistedSteps + 1 : 0;
    // The recovery step spans several frames. Never reuse it as one frame of velocity.
    haveMotion = !recovering;
    motion = recovering ? Pose3D::Identity() : increment;
    pose = referencePose * step;
    relative = step;
    // A gap invalidates the accumulated gyro angle. Anchor again after recovery.
    const bool missingYaw = !gyroYawRadians || !std::isfinite(*gyroYawRadians);
    const bool fallback = fullRotation ? !locked : (yawMode == YawMode::Fixed && missingYaw);
    const bool promote = !keyframes || recovering || fallback ||
                         step.translation().norm() >= .20 || fine.fitness_ < .65 ||
                         Eigen::AngleAxisd(step.linear()).angle() >= std::acos(-1.) / 12;
    yawSinceReference = missingYaw ? std::nullopt : gyroYawRadians;
    keepScan(promote);
    const auto state = recovering ? TrackingState::Recovered :
                       assisted ? TrackingState::Assisted : TrackingState::Tracking;
    return {pose, fine.fitness_, fine.inlier_rmse_, state, {}, locked};
}
}
