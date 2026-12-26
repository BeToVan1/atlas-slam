#pragma once
#include "oak_camera.hpp"
#include <stdexcept>
#include <string>

namespace atlas {
struct SyncOptions {
    std::string experiment;
    bool compareCoverage = false;
    FilterMode filters = FilterMode::Off;
    SubpixelMode subpixel = SubpixelMode::Off;

    bool axisTrial() const {
        return experiment == "--yaw" || experiment == "--pitch" || experiment == "--roll";
    }

    bool compare() const {
        return experiment == "--compare" || experiment == "--stationary" || experiment == "--forward";
    }

    const char* cue(double seconds) const {
        if (seconds < 5 || experiment == "--stationary") return "HOLD STILL";
        if (axisTrial()) {
            if (seconds >= 15) return "HOLD STILL";
            if (experiment == "--pitch") return "TILT LENSES UP about 45 degrees";
            if (experiment == "--roll") return "ROLL LEFT about 45 degrees (left end down, from behind)";
            return "TURN RIGHT about 45 degrees";
        }
        if (experiment == "--forward")
            return seconds < 11 ? "MOVE CAMERA FORWARD one paper length" : "HOLD STILL";
        return seconds < 15 ? "TURN RIGHT 90 degrees total" : "HOLD STILL";
    }
};

inline SyncOptions parseSyncOptions(int argc, const char* const* argv) {
    const char* usage = "Usage: atlas_sync [--turn | --compare | --stationary | --forward | --yaw | --pitch | --roll] [--subpixel off|3] [--compare-coverage] [--filters off|speckle]";
    SyncOptions options;
    bool havePrecision = false, haveFilters = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--compare-coverage" && !options.compareCoverage) {
            options.compareCoverage = true;
        } else if (arg == "--filters" && !haveFilters && i + 1 < argc) {
            const std::string value = argv[++i];
            if (value != "off" && value != "speckle") throw std::invalid_argument(usage);
            options.filters = value == "speckle" ? FilterMode::Speckle : FilterMode::Off;
            haveFilters = true;
        } else if (arg == "--subpixel" && !havePrecision && i + 1 < argc) {
            const std::string value = argv[++i];
            if (value != "off" && value != "3") throw std::invalid_argument(usage);
            options.subpixel = value == "3" ? SubpixelMode::ThreeBits : SubpixelMode::Off;
            havePrecision = true;
        } else if (options.experiment.empty() && (arg == "--turn" || arg == "--compare" ||
                   arg == "--stationary" || arg == "--forward" || arg == "--yaw" ||
                   arg == "--pitch" || arg == "--roll")) {
            options.experiment = arg;
        } else throw std::invalid_argument(usage);
    }
    if ((options.compareCoverage || haveFilters) && !options.compare()) throw std::invalid_argument(usage);
    return options;
}
}
