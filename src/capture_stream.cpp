#include "capture_stream.hpp"
#include <utility>

CaptureStream::CaptureStream(Camera& camera, Policy policy)
    : policy(policy), worker([this, &camera] { produce(camera); }) {}

CaptureStream::~CaptureStream() {
    {
        std::lock_guard<std::mutex> lock(mutex);
        cancelled = true;
    }
    changed.notify_one();
    worker.join(); // Never wait for the worker while holding its mutex.
}

void CaptureStream::produce(Camera& camera) {
    std::exception_ptr error;
    try {
        camera.start();
        while (true) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock, [this] { return cancelled || policy == Policy::Latest || !pending; });
                if (cancelled) break;
            }

            // Only the producer uses the camera. Keep slow I/O outside the lock.
            auto frame = camera.capture();
            if (!frame) break;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (cancelled) break;
                // Latest can overwrite a frame before ICP sees it. Carry its
                // rotation forward only if the entire interval is covered.
                if (pending) {
                    if (pending->yawRadians && frame->yawRadians)
                        *frame->yawRadians += *pending->yawRadians;
                    else
                        frame->yawRadians.reset();
                }
                pending = std::move(frame);
            }
            changed.notify_one();
        }
    } catch (...) {
        error = std::current_exception();
    }
    camera.stop();
    {
        std::lock_guard<std::mutex> lock(mutex);
        failure = error;
        finished = true;
    }
    changed.notify_one();
}

std::optional<DepthFrame> CaptureStream::next() {
    std::unique_lock<std::mutex> lock(mutex);
    changed.wait(lock, [this] { return pending || finished; });
    if (failure) std::rethrow_exception(failure);
    if (!pending) return std::nullopt;

    auto frame = std::move(pending);
    pending.reset(); // Moving an optional does not mark it empty.
    lock.unlock();
    changed.notify_one();
    return frame;
}
