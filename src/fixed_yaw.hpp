#pragma once
#include "geometry3d.hpp"
#include <open3d/pipelines/registration/Registration.h>
#include <open3d/pipelines/registration/RobustKernel.h>
#include <Eigen/Cholesky>
#include <cmath>
#include <utility>

namespace atlas {
// Fit a relative step in the same Y-X-Z order as cameraPose. Only the two
// tilt angles and three translation components participate in the solve.
inline open3d::pipelines::registration::RegistrationResult fixedYawICP(
        const Cloud& source, const Cloud& target, double distance,
        const Eigen::Matrix4d& seed, double yaw,
        const open3d::pipelines::registration::RobustKernel& kernel) {
    using namespace open3d::pipelines::registration;
    using Eigen::AngleAxisd;
    using Eigen::Vector3d;
    using Row = Eigen::Matrix<double, 5, 1>;

    const AngleAxisd heading(yaw, Vector3d::UnitY());
    const Vector3d pitchAxis = heading * Vector3d::UnitX();
    double x = std::atan2(-seed(1, 2), std::hypot(seed(0, 2), seed(2, 2)));
    double z = std::atan2(seed(1, 0), seed(1, 1));
    Pose3D step(seed);
    auto rotate = [&] {
        step.linear() = (heading * AngleAxisd(x, Vector3d::UnitX()) *
                         AngleAxisd(z, Vector3d::UnitZ())).toRotationMatrix();
    };
    rotate();
    auto fit = EvaluateRegistration(source, target, distance, step.matrix());
    for (int iteration = 0; iteration < 30; ++iteration) {
        if (fit.correspondence_set_.size() < 5) return RegistrationResult();
        const Vector3d rollAxis = step.linear().col(2);
        Eigen::Matrix<double, 5, 5> system = Eigen::Matrix<double, 5, 5>::Zero();
        Row rhs = Row::Zero();
        for (const auto& match : fit.correspondence_set_) {
            const Vector3d p = step.linear() * source.points_[match[0]];
            const auto& normal = target.normals_[match[1]];
            const double error = normal.dot(p + step.translation() - target.points_[match[1]]);
            // Derivatives of the signed point-to-plane distance for X tilt, Z tilt and XYZ.
            const Vector3d torque = p.cross(normal);
            Row j;
            j << torque.dot(pitchAxis), torque.dot(rollAxis), normal;
            const double weight = kernel.Weight(error);
            system.noalias() += weight * j * j.transpose();
            rhs.noalias() -= weight * error * j;
        }
        // Small damping keeps weak directions finite. Tracker3D still checks surface support.
        system.diagonal().array() += 1e-9 * system.trace();
        const Row delta = system.ldlt().solve(rhs);
        if (!delta.allFinite() || std::abs(x + delta[0]) >= std::acos(-1.) / 2)
            return RegistrationResult();
        x += delta[0];
        z += delta[1];
        step.translation() += delta.tail<3>();
        rotate();
        auto next = EvaluateRegistration(source, target, distance, step.matrix());
        if (std::abs(next.fitness_ - fit.fitness_) < 1e-6 &&
            std::abs(next.inlier_rmse_ - fit.inlier_rmse_) < 1e-6) return next;
        fit = std::move(next);
    }
    return fit;
}
}
