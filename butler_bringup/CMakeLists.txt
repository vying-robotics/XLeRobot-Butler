cmake_minimum_required(VERSION 3.20)
project(butler_bringup)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY calibration config launch maps udev
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
