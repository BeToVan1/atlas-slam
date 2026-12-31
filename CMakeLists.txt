cmake_minimum_required(VERSION 3.21)
project(Atlas LANGUAGES CXX)

find_package(Threads REQUIRED)
add_library(atlas_camera src/simulated_camera.cpp src/recording.cpp src/capture_stream.cpp)
target_link_libraries(atlas_camera PUBLIC Threads::Threads)
target_include_directories(atlas_camera PUBLIC src)
target_compile_features(atlas_camera PUBLIC cxx_std_17)

add_executable(atlas src/main.cpp)
target_link_libraries(atlas PRIVATE atlas_camera)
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

add_executable(atlas_interpolate src/interpolate.cpp)
target_compile_features(atlas_interpolate PRIVATE cxx_std_17)

add_executable(atlas_gyro src/gyro_replay.cpp)
target_compile_features(atlas_gyro PRIVATE cxx_std_17)

if(BUILD_TESTING)
    add_executable(sensor_timing_test tests/sensor_timing_test.cpp)
    target_include_directories(sensor_timing_test PRIVATE src)
    target_compile_features(sensor_timing_test PRIVATE cxx_std_17)
    add_test(NAME sensor_timing COMMAND sensor_timing_test)

    add_executable(gyro_test tests/gyro_test.cpp)
    target_include_directories(gyro_test PRIVATE src)
    target_compile_features(gyro_test PRIVATE cxx_std_17)
    add_test(NAME gyro_integration COMMAND gyro_test)

    add_executable(capture_stream_test tests/capture_stream_test.cpp)
    target_link_libraries(capture_stream_test PRIVATE atlas_camera)
    add_test(NAME capture_stream COMMAND capture_stream_test)
    set_tests_properties(capture_stream PROPERTIES TIMEOUT 10)

    add_executable(recording_test tests/recording_test.cpp)
    target_link_libraries(recording_test PRIVATE atlas_camera)
    add_test(NAME recording_roundtrip COMMAND recording_test)

    add_executable(depth_warmup_test tests/depth_warmup_test.cpp)
    target_link_libraries(depth_warmup_test PRIVATE atlas_camera)
    add_test(NAME depth_warmup COMMAND depth_warmup_test)

    add_executable(camera_test tests/camera_test.cpp)
    target_link_libraries(camera_test PRIVATE atlas_camera)
    add_test(NAME camera_contract COMMAND camera_test)
    add_test(NAME camera_preview COMMAND atlas --preview)
    set_tests_properties(camera_preview PROPERTIES PASS_REGULAR_EXPRESSION "Frame 35 ")
endif()

option(ATLAS_WITH_DEPTHAI "Enable OAK stereo depth preview" OFF)
if(ATLAS_WITH_DEPTHAI)
    find_package(depthai CONFIG REQUIRED)
    target_sources(atlas_camera PRIVATE src/oak_camera.cpp src/rgbd_camera.cpp)
    target_link_libraries(atlas_camera PRIVATE depthai::core)
    target_compile_definitions(atlas PRIVATE ATLAS_WITH_DEPTHAI)
    find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc highgui imgcodecs)
    add_executable(atlas_color src/color_snapshot.cpp)
    target_link_libraries(atlas_color PRIVATE atlas_camera opencv_imgcodecs)
    add_dependencies(atlas_color atlas)
    add_executable(atlas_depth_check src/depth_check.cpp)
    target_link_libraries(atlas_depth_check PRIVATE atlas_camera ${OpenCV_LIBS})
    add_dependencies(atlas_depth_check atlas)
    add_executable(atlas_sync src/sync.cpp)
    target_link_libraries(atlas_sync PRIVATE atlas_camera depthai::core)
    add_dependencies(atlas_sync atlas)  # Share OAK runtime DLLs.
    add_executable(atlas_imu src/imu.cpp)
    target_compile_features(atlas_imu PRIVATE cxx_std_17)
    target_link_libraries(atlas_imu PRIVATE depthai::core)
    add_dependencies(atlas_imu atlas)  # Share the OAK runtime DLLs.
    add_executable(atlas_depth src/depth_preview.cpp)
    target_link_libraries(atlas_depth PRIVATE atlas_camera ${OpenCV_LIBS})
    add_dependencies(atlas_depth atlas)  # Use the same runtime DLLs as atlas.
    if(BUILD_TESTING)
        add_executable(oak_test tests/oak_test.cpp)
        target_link_libraries(oak_test PRIVATE atlas_camera depthai::core)
        add_dependencies(oak_test atlas)  # Shares the runtime DLLs copied beside atlas.
        add_test(NAME oak_conversion COMMAND oak_test)
    endif()
    if(WIN32)
        # The Windows SDK also ships runtime libraries outside its CMake targets.
        add_custom_command(TARGET atlas POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_RUNTIME_DLLS:atlas> $<TARGET_FILE_DIR:atlas>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE_DIR:depthai::core>/libusb-1.0$<$<CONFIG:Debug>:d>.dll"
                "$<TARGET_FILE_DIR:depthai::core>/dynamic_calibration$<$<CONFIG:Debug>:d>.dll"
                $<TARGET_FILE_DIR:atlas>
            COMMAND_EXPAND_LISTS)
    endif()
endif()

option(ATLAS_WITH_OPEN3D "Build the Eigen and Open3D geometry tools" OFF)
if(ATLAS_WITH_OPEN3D)
    # The Windows SDK bundles matching Eigen headers. Its release DLL must not
    # exchange C++ containers with the Debug runtime. Use a separate build tree.
    if(MSVC)
        if(CMAKE_CONFIGURATION_TYPES)
            set(CMAKE_CONFIGURATION_TYPES Release)
        elseif(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
            message(FATAL_ERROR "Use Release for the Windows Open3D SDK")
        endif()
    endif()
    if(MSVC AND NOT Open3D_DIR)
        include(FetchContent)
        FetchContent_Declare(open3d_sdk
            URL https://github.com/isl-org/Open3D/releases/download/v0.20.0/open3d-devel-windows-amd64-0.20.0.zip
            URL_HASH SHA256=ae2843b64da4d82e0cabf82462a9fda12921ea5be9a9d593f14a7a21a44a97fe)
        FetchContent_MakeAvailable(open3d_sdk)
        set(Open3D_DIR "${open3d_sdk_SOURCE_DIR}/CMake")
    endif()
    find_package(Open3D CONFIG REQUIRED)
    add_library(atlas_geometry src/geometry3d.cpp src/tracker3d.cpp src/voxel_map.cpp)
    find_package(OpenMP QUIET)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(atlas_geometry PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_link_libraries(atlas_geometry PUBLIC atlas_camera Open3D::Open3D)

    function(atlas_geometry_tool name source)
        add_executable(${name} ${source})
        target_link_libraries(${name} PRIVATE atlas_geometry)
        if(WIN32)
            add_custom_command(TARGET ${name} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:${name}> $<TARGET_FILE_DIR:${name}>
                COMMAND_EXPAND_LISTS)
        endif()
    endfunction()

    atlas_geometry_tool(atlas_rotation src/rotation_replay.cpp)
    atlas_geometry_tool(atlas_track src/track.cpp)
    if(ATLAS_WITH_DEPTHAI)
        find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc highgui imgcodecs features2d calib3d)
        target_compile_definitions(atlas_sync PRIVATE ATLAS_WITH_OPEN3D)
        target_link_libraries(atlas_sync PRIVATE atlas_geometry)
        if(WIN32)
            add_custom_command(TARGET atlas_sync POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:atlas_sync> $<TARGET_FILE_DIR:atlas_sync>
                COMMAND_EXPAND_LISTS)
        endif()
        target_compile_definitions(atlas_track PRIVATE ATLAS_WITH_DEPTHAI)
        target_link_libraries(atlas_track PRIVATE opencv_highgui opencv_imgproc)
        add_dependencies(atlas_track atlas)  # Copy DepthAI runtime DLLs alongside the tracker.
        atlas_geometry_tool(atlas_keyframes src/keyframes.cpp)
        target_link_libraries(atlas_keyframes PRIVATE opencv_highgui opencv_imgproc opencv_imgcodecs opencv_features2d opencv_calib3d)
        add_dependencies(atlas_keyframes atlas)
        if(BUILD_TESTING)
            atlas_geometry_tool(keyframe_test tests/keyframe_test.cpp)
            target_link_libraries(keyframe_test PRIVATE opencv_imgcodecs opencv_imgproc opencv_features2d opencv_calib3d)
            add_test(NAME rgbd_keyframes COMMAND keyframe_test)
            atlas_geometry_tool(room_preview_test tests/room_preview_test.cpp)
            target_link_libraries(room_preview_test PRIVATE opencv_highgui opencv_imgproc)
            add_test(NAME room_preview COMMAND room_preview_test)
        endif()
    endif()
    atlas_geometry_tool(atlas_cloud src/cloud.cpp)
    atlas_geometry_tool(atlas_surface src/surface.cpp)
    atlas_geometry_tool(atlas_align src/align.cpp)
    atlas_geometry_tool(atlas_smooth src/smooth.cpp)
    atlas_geometry_tool(atlas_room src/room.cpp)
    target_sources(atlas_room PRIVATE src/stationary_check.cpp)
    if(NOT ATLAS_WITH_DEPTHAI)
        find_package(OpenCV QUIET COMPONENTS core imgproc)
    endif()
    if(OpenCV_FOUND)
        target_link_libraries(atlas_room PRIVATE opencv_core opencv_imgproc)
        target_compile_definitions(atlas_room PRIVATE ATLAS_WITH_PANORAMA)
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(atlas_room PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(BUILD_TESTING)
        atlas_geometry_tool(rotation_test tests/rotation_test.cpp)
        add_test(NAME rotation COMMAND rotation_test)
        atlas_geometry_tool(stillness_test tests/stillness_test.cpp)
        add_test(NAME stillness COMMAND stillness_test)
        atlas_geometry_tool(voxel_map_test tests/voxel_map_test.cpp)
        add_test(NAME voxel_map COMMAND voxel_map_test)
        atlas_geometry_tool(tracker3d_test tests/tracker3d_test.cpp)
        add_test(NAME tracker3d COMMAND tracker3d_test)
        set_tests_properties(tracker3d PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
        atlas_geometry_tool(geometry3d_test tests/geometry3d_test.cpp)
        add_test(NAME geometry3d COMMAND geometry3d_test)
        add_test(NAME cloud_preview COMMAND atlas_cloud)
    endif()
endif()
