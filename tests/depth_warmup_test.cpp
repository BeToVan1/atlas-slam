#include "depth_warmup.hpp"
#include <limits>
#include <stdexcept>

namespace {
class TestCamera final : public Camera {
public:
    std::vector<int> counts;
    std::size_t index = 0;
    void start() override { index = 0; }
    void stop() noexcept override {}
    std::optional<DepthFrame> capture() override {
        if (index == counts.size()) return std::nullopt;
        DepthFrame frame{index, 10, 1, {5, 5, 5, 0}, std::vector<double>(10)};
        std::fill_n(frame.meters.begin(), counts[index++], 1.0);
        frame.meters.back() = std::numeric_limits<double>::infinity();
        return frame;
    }
};

void check(bool ok) {
    if (!ok) throw std::runtime_error("Unexpected depth warm-up result");
}
}

int main() {
    TestCamera camera;
    camera.counts.assign(16, 4);
    camera.start();
    auto result = warmUpDepth(camera);
    check(result.ready && result.consumed == 15);
    check(camera.capture().value().sequence == 15);

    // Two passing checks followed by a miss must reset the streak.
    camera.counts.assign(19, 4);
    camera.counts[14] = 3;
    camera.start();
    result = warmUpDepth(camera);
    check(result.ready && result.consumed == 18);
    check(camera.capture().value().sequence == 18);

    camera.counts.assign(31, 3);
    camera.start();
    result = warmUpDepth(camera);
    check(!result.ready && result.consumed == 30 && camera.index == 30);

    camera.counts[27] = camera.counts[28] = camera.counts[29] = 4;
    camera.start();
    result = warmUpDepth(camera);
    check(result.ready && result.consumed == 30);

    camera.counts.assign(14, 4);
    camera.start();
    result = warmUpDepth(camera);
    check(!result.ready && result.consumed == 14);

    camera.counts = {4, 4};
    camera.start();
    result = warmUpDepth(camera);
    check(!result.ready && result.consumed == 2);
}
