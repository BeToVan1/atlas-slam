#include "recording.hpp"
#include <cmath>
#include <chrono>
#include <filesystem>
#include <stdexcept>

namespace {
// Version 1 uses native byte order and 64-bit floating-point measurements.
static_assert(sizeof(double) == 8 && sizeof(int) == 4);
constexpr char header[] = "ATLAS01";

template<class T>
void writeValue(std::ostream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

template<class T>
T readValue(std::istream& in) {
    T value;
    if (!in.read(reinterpret_cast<char*>(&value), sizeof(value)))
        throw std::runtime_error("Incomplete frame metadata");
    return value;
}

std::size_t pixelCount(const DepthFrame& frame) {
    // Bound allocations even when a damaged header supplies huge dimensions.
    if (frame.width <= 0 || frame.height <= 0 || frame.width > 8192 || frame.height > 8192 ||
        frame.width * frame.height > 16 * 1024 * 1024)
        throw std::runtime_error("Invalid recording dimensions");
    return frame.width * frame.height;
}

void validate(const DepthFrame& frame) {
    const auto& k = frame.intrinsics;
    if (frame.meters.size() != pixelCount(frame) || !std::isfinite(k.fx) ||
        !std::isfinite(k.fy) || k.fx <= 0 || k.fy <= 0 ||
        !std::isfinite(k.cx) || !std::isfinite(k.cy))
        throw std::runtime_error("Invalid depth frame metadata");
    for (double depth : frame.meters)
        if (!std::isfinite(depth) || depth < 0)
            throw std::runtime_error("Invalid depth measurement");
}
}

std::size_t recordFrames(Camera& source, const std::string& path, std::size_t limit,
                         RecordingStats* stats) {
    if (std::filesystem::exists(path))
        throw std::runtime_error("Recording already exists. Choose another filename.");
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot create recording: " + path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(header, sizeof(header));
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    if (stats) *stats = {};
    std::uint64_t previous = 0;
    const auto start = Clock::now();
    std::size_t count = 0;
    while (count < limit) {
        const auto beforeCapture = Clock::now();
        auto frame = source.capture();
        if (!frame) break;
        const auto captured = Clock::now();
        validate(*frame);
        const auto validated = Clock::now();
        out.put('F');
        writeValue(out, frame->sequence);
        writeValue(out, frame->width);
        writeValue(out, frame->height);
        const auto& k = frame->intrinsics;
        for (double value : {k.fx, k.fy, k.cx, k.cy}) writeValue(out, value);
        out.write(reinterpret_cast<const char*>(frame->meters.data()),
                  frame->meters.size() * sizeof(double));
        if (stats) {
            stats->writeMs += Milliseconds(Clock::now() - validated).count();
            stats->captureMs += Milliseconds(captured - beforeCapture).count();
            stats->validationMs += Milliseconds(validated - captured).count();
            // The first sequence number may follow any number of warm-up frames.
            if (count && frame->sequence > previous)
                stats->missing += frame->sequence - previous - 1;
            else if (count)
                ++stats->nonIncreasing;
            previous = frame->sequence;
        }
        ++count;
    }
    out.put('E'); // A clean end is distinguishable from a disconnected camera or disk error.
    out.close();
    if (stats) stats->elapsedMs = Milliseconds(Clock::now() - start).count();
    return count;
}

void PlaybackCamera::start() {
    if (input.is_open()) throw std::logic_error("Playback already running");
    input.open(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open recording: " + path);
    for (char expected : header) {
        if (input.get() != expected) {
            stop();
            throw std::runtime_error("Invalid or unsupported ATLAS recording");
        }
    }
    finished = false;
}

std::optional<DepthFrame> PlaybackCamera::capture() {
    if (!input.is_open()) throw std::logic_error("Playback is stopped");
    if (finished) return std::nullopt;
    const int marker = input.get();
    if (marker == 'E') {
        if (input.peek() != EOF || input.bad()) throw std::runtime_error("Invalid recording end");
        finished = true;
        return std::nullopt;
    }
    if (marker != 'F') throw std::runtime_error("Missing frame or end marker");

    DepthFrame frame{};
    frame.sequence = readValue<std::uint64_t>(input);
    frame.width = readValue<int>(input);
    frame.height = readValue<int>(input);
    frame.intrinsics = {readValue<double>(input), readValue<double>(input),
                        readValue<double>(input), readValue<double>(input)};
    frame.meters.resize(pixelCount(frame));
    if (!input.read(reinterpret_cast<char*>(frame.meters.data()),
                    frame.meters.size() * sizeof(double)))
        throw std::runtime_error("Incomplete depth image");
    validate(frame);
    return frame;
}

void PlaybackCamera::stop() noexcept {
    if (input.is_open()) input.close();
}
