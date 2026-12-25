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
    camera.counts = {4, 4, 3, 4, 4, 4, 0};
    camera.start();
    auto result = warmUpDepth(camera);
    check(result.ready && result.consumed == 6);
    check(camera.capture().value().sequence == 6);

    camera.counts.assign(31, 3);
    camera.start();
    result = warmUpDepth(camera);
    check(!result.ready && result.consumed == 30 && camera.index == 30);

    camera.counts[27] = camera.counts[28] = camera.counts[29] = 4;
    camera.start();
    result = warmUpDepth(camera);
    check(result.ready && result.consumed == 30);

    camera.counts = {4, 4};
    camera.start();
    result = warmUpDepth(camera);
    check(!result.ready && result.consumed == 2);
}
