#pragma once
#include "camera.hpp"
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

// One producer, one consumer. The camera must outlive the stream.
class CaptureStream {
public:
    explicit CaptureStream(Camera& camera);
    ~CaptureStream();
    std::optional<DepthFrame> next();

private:
    void produce(Camera& camera);

    std::mutex mutex;
    std::condition_variable changed;
    std::optional<DepthFrame> pending; // A queue with room for one frame.
    bool cancelled = false;
    bool finished = false;
    std::exception_ptr failure;
    std::thread worker; // Start only after all shared state is initialized.
};
