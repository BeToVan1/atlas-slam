#include "capture_stream.hpp"
#include <future>
#include <iostream>
#include <stdexcept>

class TestCamera final : public Camera {
public:
    std::promise<void> captured;
    std::thread::id producer;
    std::promise<void> ended;
    bool stopped = false;
    bool fail = false;
    int index = 0;

    void start() override { producer = std::this_thread::get_id(); }
    std::optional<DepthFrame> capture() override {
        if (index == 0) captured.set_value();
        if (fail && index == 1) throw std::runtime_error("sensor disconnected");
        if (index == 500) return std::nullopt;
        const auto n = static_cast<std::uint64_t>(index++);
        return DepthFrame{n, 1, 1, {1,1,0,0}, {double(n)}};
    }
    void stop() noexcept override { stopped = true; ended.set_value(); }
};

int main() try {
    TestCamera camera;
    {
        CaptureStream stream(camera);
        for (int i = 0; i < 500; ++i) {
            auto frame = stream.next();
            if (!frame || frame->sequence != i || frame->meters.at(0) != i) return 1;
        }
        if (stream.next() || stream.next()) return 2;
    }
    if (!camera.stopped || camera.producer == std::this_thread::get_id()) return 3;

    TestCamera abandoned;
    {
        auto ready = abandoned.captured.get_future();
        CaptureStream stream(abandoned);
        ready.wait(); // No consumer. The producer must stop even with a full slot.
    }
    if (!abandoned.stopped || abandoned.index != 1) return 4;

    // A slow live consumer sees the newest frame instead of a backlog.
    TestCamera live;
    auto ended = live.ended.get_future();
    {
        CaptureStream stream(live, CaptureStream::Policy::Latest);
        ended.wait();
        if (stream.next().value().sequence != 499 || stream.next()) return 9;
    }

    TestCamera broken;
    broken.fail = true;
    {
        CaptureStream stream(broken);
        if (stream.next().value().sequence != 0) return 5;
        try {
            stream.next();
            return 6;
        } catch (const std::runtime_error& error) {
            if (std::string(error.what()) != "sensor disconnected") throw;
        }
    }
    return broken.stopped ? 0 : 7;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 8;
}
