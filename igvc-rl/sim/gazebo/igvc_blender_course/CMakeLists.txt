cmake_minimum_required(VERSION 3.16)
project(igvc_blender_course)
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
set(ROBOT_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../src/igvc_rl")
add_library(obstacle_detection_core STATIC
  "${ROBOT_SOURCE_DIR}/perception/cpp/obstacle_detection.cpp"
  "${ROBOT_SOURCE_DIR}/perception/cpp/ground_filter.cpp")
target_link_libraries(obstacle_detection_core PRIVATE Eigen3::Eigen)
target_compile_features(obstacle_detection_core PUBLIC cxx_std_17)
target_include_directories(obstacle_detection_core PUBLIC
  $<BUILD_INTERFACE:${ROBOT_SOURCE_DIR}/perception/cpp/include>)
add_executable(obstacle_detector "${ROBOT_SOURCE_DIR}/ros/cpp/obstacle_detector_node.cpp")
target_link_libraries(obstacle_detector obstacle_detection_core)
ament_target_dependencies(obstacle_detector
  rclcpp sensor_msgs std_msgs geometry_msgs visualization_msgs rcl_interfaces tf2 tf2_ros)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(obstacle_detection_core PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_options(obstacle_detector PRIVATE -Wall -Wextra -Wpedantic)
endif()
install(TARGETS obstacle_detector DESTINATION lib/${PROJECT_NAME})
ament_python_install_package(igvc_rl PACKAGE_DIR ../../../src/igvc_rl)
install(DIRECTORY models worlds launch config DESTINATION share/${PROJECT_NAME})
install(FILES README.md PROVENANCE.json VERIFICATION.json RUNTIME_FIXES.json RUNTIME_VERIFICATION.json DESTINATION share/${PROJECT_NAME})
install(PROGRAMS verify_target.sh DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS tools/verify_camera.py DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS tools/pov_demo.py DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS tools/astar_controller.py DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS tools/verify_lidar.py DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS "${ROBOT_SOURCE_DIR}/ros/obstacle_detector_compat.py"
  DESTINATION lib/${PROJECT_NAME} RENAME obstacle_detector.py)
install(PROGRAMS "${ROBOT_SOURCE_DIR}/ros/white_line_detector.py"
  DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS "${ROBOT_SOURCE_DIR}/ros/verify_navigation_view.py"
  DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS tools/log_navigation.sh DESTINATION lib/${PROJECT_NAME})
install(FILES ../../fixtures/course_6200/metadata.json
  DESTINATION share/${PROJECT_NAME}/courses RENAME course_6200.json)
install(FILES ../../../configs/robot/provisional_skid_steer.yaml
  DESTINATION share/${PROJECT_NAME}/config)
install(FILES POV.md RAMP.md RAMP_RESULTS.json RAMP_TEAM_LOG.md DESTINATION share/${PROJECT_NAME})
install(DIRECTORY ../../../robot/description DESTINATION share/${PROJECT_NAME})
# Also keep a resource-relative executable for direct share-directory checks.
install(PROGRAMS verify_target.sh DESTINATION share/${PROJECT_NAME})
include(CTest)
if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  add_executable(obstacle_core_probe "${ROBOT_SOURCE_DIR}/perception/cpp/test/obstacle_core_probe.cpp")
  target_link_libraries(obstacle_core_probe obstacle_detection_core)
  ament_add_pytest_test(obstacle_core_parity
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/perception/test_cpp_obstacles.py"
    ENV "IGVC_OBSTACLE_CORE_PROBE=${CMAKE_CURRENT_BINARY_DIR}/obstacle_core_probe"
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/../../../src")
  ament_add_pytest_test(obstacle_ros_integration
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/ros/test_obstacle_detector.py"
    ENV "IGVC_OBSTACLE_EXECUTABLE=${CMAKE_CURRENT_BINARY_DIR}/obstacle_detector"
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/../../../src"
    TIMEOUT 90)
  ament_add_pytest_test(white_line_geometry
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/perception/test_white_lines.py"
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/../../../src")
  ament_add_pytest_test(white_line_ros_integration
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/ros/test_white_line_detector.py"
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/../../../src"
    TIMEOUT 30)
  ament_add_pytest_test(visualization_description
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/ros/test_visualization_description.py"
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/../../../src")
endif()
ament_package()
