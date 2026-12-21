#include "tracker3d.hpp"
#include <open3d/pipelines/registration/Registration.h>
#include <open3d/pipelines/registration/RobustKernel.h>
#include <open3d/pipelines/registration/TransformationEstimation.h>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

namespace atlas {
namespace reg = open3d::pipelines::registration;

Estimate Tracker3D::update(const DepthFrame& frame) {
    Cloud current = localCloud(frame);
    if (current.points_.size() < 100 || current.points_.size() < .4 * frame.meters.size())
        throw std::runtime_error("Insufficient valid depth");
    current.EstimateNormals(open3d::geometry::KDTreeSearchParamKNN(12));
    if (previous.IsEmpty()) {
        previous = std::move(current);
        return {pose, 1, 0};
    }

    // The last relative motion predicts the next step. Start with a wide
    // correspondence search, then refine using only closer neighbors.
    const reg::TransformationEstimationPointToPlane plane(
        std::make_shared<reg::HuberLoss>(.025));
    const auto coarse = reg::RegistrationICP(current, previous, .35, motion.matrix(), plane);
    auto fine = reg::RegistrationICP(current, previous, .10, coarse.transformation_, plane);
    if (!fine.transformation_.allFinite() || fine.correspondence_set_.empty() || fine.fitness_ < .45 ||
        !std::isfinite(fine.inlier_rmse_) || fine.inlier_rmse_ > .075)
        throw std::runtime_error("Unreliable 3D alignment");

    // ICP maps current points into the previous camera's coordinate system.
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
        throw std::runtime_error("Too few independent surface directions");
    const bool assisted = axes.eigenvalues()[0] < .01;
    if (assisted) {
        if (!haveMotion || assistedSteps >= 2)
            throw std::runtime_error("Insufficient geometry for sustained tracking");
        const Eigen::Vector3d weak = axes.eigenvectors().col(0);
        step.translation() += weak * weak.dot(motion.translation() - step.translation());
        fine = reg::EvaluateRegistration(current, previous, .10, step.matrix());
        if (fine.fitness_ < .45 || !std::isfinite(fine.inlier_rmse_) || fine.inlier_rmse_ > .075)
            throw std::runtime_error("Insufficient overlap after motion correction");
    }
    assistedSteps = assisted ? assistedSteps + 1 : 0;
    haveMotion = true;
    motion = step;
    pose = pose * motion;
    previous = std::move(current);
    return {pose, fine.fitness_, fine.inlier_rmse_, assisted};
}
}
