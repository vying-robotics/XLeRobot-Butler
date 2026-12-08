cmake_minimum_required(VERSION 3.20)
project(butler_bringup)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY calibration config launch maps udev
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  # Python lint (scripts, launch files)
  find_package(ament_cmake_flake8 REQUIRED)
  find_package(ament_cmake_pep257 REQUIRED)
  # Shared lint settings: ament_flake8.ini at the repository root; pep257 with the same docstring exceptions
  find_file(XLEROBOT_FLAKE8_CONFIG ament_flake8.ini
    PATHS "${CMAKE_CURRENT_SOURCE_DIR}/.." "${CMAKE_CURRENT_SOURCE_DIR}/../.." NO_DEFAULT_PATH)
  if(XLEROBOT_FLAKE8_CONFIG)   # else ament defaults (package outside its repo): flake8 test reports it
    ament_flake8(CONFIG_FILE "${XLEROBOT_FLAKE8_CONFIG}")
  else()
    ament_flake8()
  endif()
  ament_pep257(--add-ignore D205 D208 D209 D213)
endif()

ament_package()
