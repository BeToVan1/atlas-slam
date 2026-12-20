#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

// Batch adapter: rows, columns, noise standard deviation (m), then depth frames.
class MotionDetector {
    int quietPairs = 0;
public:
    const char* compare(const std::vector<double>& before,
                        const std::vector<double>& now, int width, double sigma) {
        double total = 0;
        int valid = 0, edges = 0;
        for (size_t i = 0; i < now.size(); ++i) {
            if (!(before[i] > 0 && now[i] > 0)) continue;
            total += std::abs(before[i] - now[i]);
            ++valid;
            // A visible depth step provides a landmark. Smooth scenes stay uncertain.
            if (i % width && now[i-1] > 0 &&
                std::abs(now[i] - now[i-1]) > std::max({0.35, 8*sigma, 0.2*std::min(now[i],now[i-1])})) ++edges;
        }
        if (valid < now.size()*0.8) {
            quietPairs = 0;
            return "invalid";
        }
        const double change = total / valid;
        // Independent Gaussian samples: expected absolute difference = 2 sigma / sqrt(pi).
        const double quiet = 2*sigma/std::sqrt(std::acos(-1.0)) + 0.003;
        if (change > quiet) {
            quietPairs = 0;
            return change > quiet + 0.01 ? "moving" : "uncertain";
        }
        if (edges < 5) {
            quietPairs = 0;
            return "uncertain";
        }
        ++quietPairs;
        return quietPairs >= 2 ? "likely_still" : "candidate";
    }
};

int main() {
    int rows, cols;
    double sigma;
    if (!(std::cin >> rows >> cols >> sigma) || rows <= 0 || cols <= 0 ||
        rows > 4096 || cols > 4096 || sigma < 0) return 1;
    std::vector<double> previous(size_t(rows)*cols), current(previous.size());
    MotionDetector detector;
    bool first = true;
    while (std::cin >> std::ws && std::cin.peek() != EOF) {
        for (auto& depth : current) if (!(std::cin >> depth)) return 1;
        if (!first) std::cout << detector.compare(previous,current,cols,sigma) << '\n';
        previous.swap(current);
        first = false;
    }
    return first ? 1 : 0;
}
