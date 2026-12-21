#pragma once
#include "geometry3d.hpp"

namespace atlas {
struct Estimate {
    Pose3D pose;  // Current camera to first camera.
    double overlap;
    double rmse;  // Distance between matched points in meters.
    bool assisted = false;
};

class Tracker3D {
public:
    Estimate update(const DepthFrame& frame);
    // Borrow the last accepted local scan until the next update.
    const Cloud& lastScan() const { return previous; }

private:
    Cloud previous;
    bool haveMotion = false;
    int assistedSteps = 0;
    Pose3D pose = Pose3D::Identity();
    Pose3D motion = Pose3D::Identity();
};
}
