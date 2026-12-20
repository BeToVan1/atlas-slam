#pragma once
#include "camera.hpp"
#include "geometry.hpp"

class SimulatedCamera final : public Camera {
public:
    ~SimulatedCamera() override { stop(); }
    void start() override;
    std::optional<DepthFrame> capture() override;
    void stop() noexcept override;

private:
    bool running = false;
    int next = 0;
};

// For synthetic benchmarks only. Real camera clients must estimate pose.
Pose roomPose(int step);
double nearestDepth(Point eye, Point ray);
