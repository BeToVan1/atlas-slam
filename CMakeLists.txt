cmake_minimum_required(VERSION 3.21)
project(Atlas LANGUAGES CXX)

add_executable(atlas src/main.cpp)
target_compile_features(atlas PRIVATE cxx_std_17)

enable_testing()
add_test(NAME wall_points COMMAND atlas)
set_tests_properties(wall_points PROPERTIES PASS_REGULAR_EXPRESSION "Saved 19200 points")
add_test(NAME wall_geometry COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_SOURCE_DIR}/check_wall.cmake)
set_tests_properties(wall_geometry PROPERTIES DEPENDS wall_points)
