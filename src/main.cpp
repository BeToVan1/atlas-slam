#include <iostream>

void printPoint(const char* label, int column, int row, double depthMeters) {
    constexpr int centerX = 320;
    constexpr int centerY = 240;
    constexpr double focalPixels = 400.0;

    const double x = (column - centerX) * depthMeters / focalPixels;
    const double y = (centerY - row) * depthMeters / focalPixels;

    std::cout << label << ": " << x << ' ' << y << ' ' << depthMeters << " m\n";
}

int main() {
    printPoint("Center", 320, 240, 2.0);
    printPoint("Right", 420, 240, 2.0);
    return 0;
}
