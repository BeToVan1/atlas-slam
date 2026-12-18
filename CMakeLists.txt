cmake_minimum_required(VERSION 3.21)
project(Atlas LANGUAGES CXX)

add_executable(atlas src/main.cpp)
target_compile_features(atlas PRIVATE cxx_std_17)

enable_testing()
add_test(NAME wall_points COMMAND atlas)
set_tests_properties(wall_points PROPERTIES
    PASS_REGULAR_EXPRESSION "Center: 0 0 2 m[\r\n]+Right: 0.5 0 2 m")
