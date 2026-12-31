#pragma once
#include "camera.hpp"
#include "live_yaw.hpp"
#include <depthai/depthai.hpp>
#include <iostream>

// Shared by both the depth-only and synchronized RGB-D pipelines.
class OakGyro {
    std::shared_ptr<dai::MessageQueue> gyro;
    atlas::LiveYaw yaw;

    void readGyro() {
        bool timeout = false;
        auto batch = gyro->get<dai::IMUData>(std::chrono::milliseconds(500), timeout);
        if (timeout || !batch) throw std::runtime_error("No OAK gyro data received.");
        for (const auto& packet : batch->packets) {
            const auto& g = packet.gyroscope;
            const double t = std::chrono::duration<double>(g.getTimestampDevice().time_since_epoch()).count();
            yaw.push({g.sequence, t}, {g.x, g.y, g.z}, std::cerr);
        }
    }
public:
    void configure(dai::Pipeline& pipeline) {
        auto device = pipeline.getDefaultDevice();
        if (!device || device->getConnectedIMU().empty() || device->getConnectedIMU() == "NONE")
            throw std::runtime_error("Live keyframe mapping requires an OAK gyro.");
        auto imu = pipeline.create<dai::node::IMU>();
        imu->enableIMUSensor(dai::IMUSensor::GYROSCOPE_RAW, 100);
        imu->setBatchReportThreshold(1);
        imu->setMaxBatchReports(10);
        gyro = imu->out.createOutputQueue(100, false);
    }

    void calibrate(std::ostream& log) {
        gyro->tryGetAll<dai::IMUData>();  // Discard the warm-up backlog.
        log << "ATLAS_STATUS Keep the camera supported and still for 5 seconds (1/3).\n";
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (!yaw.ready()) {
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("OAK gyro calibration timed out.");
            readGyro();
        }
    }

    void attach(DepthFrame& frame, dai::ImgFrame& image) {
        using Clock = std::chrono::steady_clock;
        const auto received = Clock::now();
        const double t = std::chrono::duration<double>(image.getTimestampDevice().time_since_epoch()).count();
        while (!yaw.covers(t)) {
            if (Clock::now() - received > std::chrono::seconds(1))
                throw std::runtime_error("OAK gyro and depth clocks are out of sync.");
            readGyro();
        }
        frame.yawRadians = yaw.atDepth(t);
        frame.gyro = std::make_shared<const atlas::GyroWindow>(yaw.snapshot());
    }
};
