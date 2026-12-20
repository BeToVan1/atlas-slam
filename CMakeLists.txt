cmake_minimum_required(VERSION 3.21)
project(Atlas LANGUAGES CXX)

add_executable(atlas src/main.cpp)
target_compile_features(atlas PRIVATE cxx_std_17)

include(CTest)
add_test(NAME capture COMMAND atlas)
set_tests_properties(capture PROPERTIES FIXTURES_SETUP scans)
add_test(NAME geometry COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_SOURCE_DIR}/check_wall.cmake)
set_tests_properties(geometry PROPERTIES FIXTURES_REQUIRED scans)
add_test(NAME room_visibility COMMAND atlas --check-room)
add_test(NAME sensor_errors COMMAND atlas --check-errors)

add_executable(atlas_motion src/motion.cpp)
target_compile_features(atlas_motion PRIVATE cxx_std_17)
