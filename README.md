# ATLAS | Indoor 3D mapping

ATLAS aims to turn a walk through a room into a 3D point cloud. A desktop C++ application will process depth frames and an ESP32 will provide handheld controls.

## First experiment

Turn a simulated depth reading into a point in space. Start with a wall two metres away. The centre pixel should land at (0, 0, 2) metres. This gives us an exact result to test before connecting hardware.

## Roadmap

- [ ] Build and test a C++ depth simulator with CMake.
- [ ] Replay recorded depth frames and export a point cloud.
- [ ] Connect an OAK-D Lite through DepthAI and estimate camera motion with RTAB-Map.
- [ ] Send start, stop and save commands from an ESP32 over USB.

Development starts on Windows. Keep room scans and recordings local.
