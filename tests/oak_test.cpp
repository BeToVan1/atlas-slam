#include "sync_options.hpp"
#include <depthai/depthai.hpp>
#include <iostream>
#include <stdexcept>

int main() try {
    const char* args[] = {"atlas_sync", "--forward", "--subpixel", "3"};
    const auto forward = atlas::parseSyncOptions(4, args);
    if (!forward.compare() || forward.subpixel != SubpixelMode::ThreeBits ||
        std::string(forward.cue(4.99)) != "HOLD STILL" ||
        std::string(forward.cue(5)).find("MOVE CAMERA") != 0 ||
        std::string(forward.cue(11)) != "HOLD STILL" ||
        atlas::parseSyncOptions(2, args).subpixel != SubpixelMode::Off)
        throw std::runtime_error("Unexpected forward trial configuration.");
    const char* filtered[] = {"atlas_sync", "--stationary", "--subpixel", "3", "--compare-coverage",
                              "--filters", "speckle", "--filters", "off"};
    const auto stationary = atlas::parseSyncOptions(7, filtered);
    if (stationary.filters != FilterMode::Speckle || !stationary.compareCoverage ||
        forward.filters != FilterMode::Off) return 20;
    for (int count : {6, 9}) {
        try {
            atlas::parseSyncOptions(count, filtered);
            return 21;
        } catch (const std::invalid_argument&) {}
    }
    const char* invalid[] = {"atlas_sync", "--forward", "--compare"};
    try {
        atlas::parseSyncOptions(3, invalid);
        return 6;
    } catch (const std::invalid_argument&) {}
    const char* paired[] = {"atlas_sync", "--compare-coverage", "--forward", "--subpixel", "3"};
    if (forward.compareCoverage || !atlas::parseSyncOptions(5, paired).compareCoverage) return 15;
    try {
        atlas::parseSyncOptions(2, paired);
        return 16;
    } catch (const std::invalid_argument&) {}
    const char* modes[] = {"--yaw", "--pitch", "--roll"};
    const char* cues[] = {"TURN RIGHT", "TILT LENSES UP", "ROLL LEFT"};
    for (int i = 0; i < 3; ++i) {
        const char* trial[] = {"atlas_sync", modes[i], "--compare-coverage"};
        const auto axis = atlas::parseSyncOptions(2, trial);
        if (!axis.axisTrial() || axis.compare() || std::string(axis.cue(4.99)) != "HOLD STILL" ||
            std::string(axis.cue(5)).find(cues[i]) != 0 || std::string(axis.cue(15)) != "HOLD STILL")
            return 17;
        try {
            atlas::parseSyncOptions(3, trial);
            return 18;
        } catch (const std::invalid_argument&) {}
    }
    dai::StereoDepthConfig config;
    config.setSubpixel(true);
    config.setSubpixelFractionalBits(5);
    const auto median = config.getMedianFilter();
    configureSubpixel(config, SubpixelMode::Preset);
    if (!config.getSubpixel() || config.getSubpixelFractionalBits() != 5)
        throw std::runtime_error("Preset was overwritten.");
    configureSubpixel(config, defaultOakSubpixel);
    if (config.getSubpixel()) throw std::runtime_error("Subpixel still enabled.");
    configureSubpixel(config, SubpixelMode::ThreeBits);
    if (!config.getSubpixel() || config.getSubpixelFractionalBits() != 3 ||
        config.getMedianFilter() != median)
        throw std::runtime_error("Unexpected stereo settings.");

    configureDecimation(config, 1);
    if (config.postProcessing.decimationFilter.decimationFactor != 1 ||
        !config.getSubpixel() || config.getMedianFilter() != median)
        throw std::runtime_error("Full resolution configuration failed.");
    configureDecimation(config, OakOptions{}.decimation);
    if (config.postProcessing.decimationFilter.decimationFactor != 2)
        throw std::runtime_error("Unexpected default decimation.");
    try {
        configureDecimation(config, 0);
        return 4;
    } catch (const std::invalid_argument&) {}

    using Median = dai::StereoDepthConfig::MedianFilter;
    config.setMedianFilter(Median::KERNEL_7x7);
    auto& post = config.postProcessing;
    post.speckleFilter.enable = post.spatialFilter.enable = post.temporalFilter.enable = true;
    configureDepthFilters(config, OakOptions{}.filters);
    if (config.getMedianFilter() != Median::KERNEL_7x7 || !post.speckleFilter.enable ||
        !post.spatialFilter.enable || !post.temporalFilter.enable)
        throw std::runtime_error("Default filter preset changed.");
    configureDepthFilters(config, FilterMode::MedianSpeckle);
    if (config.getMedianFilter() != Median::KERNEL_7x7 || !post.speckleFilter.enable ||
        post.spatialFilter.enable || post.temporalFilter.enable)
        throw std::runtime_error("Expected only median and speckle filtering.");
    for (auto mode : {FilterMode::Off, FilterMode::Median, FilterMode::Speckle,
                      FilterMode::Spatial, FilterMode::Temporal}) {
        configureDepthFilters(config, mode);
        if (config.getMedianFilter() != (mode == FilterMode::Median ? Median::KERNEL_7x7 : Median::MEDIAN_OFF) ||
            post.speckleFilter.enable != (mode == FilterMode::Speckle) ||
            post.spatialFilter.enable != (mode == FilterMode::Spatial) ||
            post.temporalFilter.enable != (mode == FilterMode::Temporal) ||
            post.decimationFilter.decimationFactor != 2 || !config.getSubpixel())
            throw std::runtime_error("Unexpected depth filter configuration.");
    }

    auto camera = makeOakCamera();
    camera->stop();
    camera->stop();
    try {
        camera->capture();
        return 1;
    } catch (const std::logic_error&) {}

    dai::ImgFrame image;
    image.setSequenceNum(17);
    image.setType(dai::ImgFrame::Type::RAW16);
    image.setWidth(3);
    image.setHeight(2);
    image.setData(std::vector<std::uint8_t>{0,0, 244,1, 232,3, 196,9, 184,11, 255,255});
    try {
        convertOakFrame(image);
        return 2; // No calibration yet.
    } catch (const std::runtime_error&) {}

    image.setTransformation(dai::ImgTransformation(3, 2, {{{400,0,1}, {0,410,0.5f}, {0,0,1}}}));
    // Aligned depth is expressed in the color camera's coordinates.
    dai::ImgFrame color;
    color.setWidth(3);
    color.setHeight(2);
    color.setTransformation(dai::ImgTransformation(3, 2, {{{300,0,1.25f}, {0,310,1}, {0,0,1}}}));
    const auto now = std::chrono::steady_clock::now();
    image.setTimestampDevice(now);
    color.setTimestampDevice(now + colorSyncLimit);
    auto aligned = convertAlignedOakFrame(image, color);
    if (aligned.intrinsics.fx != 300 || aligned.intrinsics.fy != 310 ||
        aligned.intrinsics.cx != 1.25 || aligned.intrinsics.cy != 1 || aligned.meters[1] != .5)
        throw std::runtime_error("Incorrect aligned depth calibration or units.");
    auto rejected = [&]() {
        try { convertAlignedOakFrame(image, color); }
        catch (const std::runtime_error&) { return true; }
        return false;
    };
    for (int sign : {-1, 1}) {
        color.setTimestampDevice(now + sign * (colorSyncLimit + std::chrono::milliseconds(1)));
        if (!rejected()) throw std::runtime_error("Accepted unsynchronized color.");
    }
    color.setTimestampDevice(now);
    color.setHeight(3);
    if (!rejected()) throw std::runtime_error("Accepted unequal image sizes.");

    auto frame = convertOakFrame(image);
    image.setData(std::vector<std::uint8_t>(12, 0));
    if (frame.sequence != 17 || frame.width != 3 || frame.height != 2 ||
        frame.intrinsics.fx != 400 || frame.intrinsics.fy != 410 ||
        frame.intrinsics.cx != 1 || frame.intrinsics.cy != 0.5 ||
        frame.meters != std::vector<double>{0, 0.5, 1, 2.5, 3, 65.535})
        throw std::runtime_error("OAK frame conversion mismatch.");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 3;
}
