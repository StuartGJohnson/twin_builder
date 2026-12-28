cmake_minimum_required(VERSION 3.26)

project(twinlidar LANGUAGES CXX)

# The C++ extension twinlidar._core (spec sec:language-split): per-point inner loops with
# NumPy arrays at the boundary. It does not link GTSAM: factors built here cannot join a
# graph of GTSAM's own Python wrapper (different pybind11 internals), so the graphs stay in
# Python and this module only supplies their numbers.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(Threads REQUIRED)
pybind11_add_module(_core cpp/src/bindings.cpp cpp/src/motion.cpp cpp/src/point_plane.cpp
                    cpp/src/spline.cpp cpp/src/voxels.cpp)
target_include_directories(_core PRIVATE cpp/include)
target_link_libraries(_core PRIVATE Eigen3::Eigen Threads::Threads)
target_compile_options(_core PRIVATE -Wall -Wextra)
install(TARGETS _core DESTINATION ${SKBUILD_PROJECT_NAME})

# Default stage configs ship inside the package (twinlidar/configs) so an installed
# wheel finds them; lidar/configs stays the single source of truth.
install(
  DIRECTORY configs/
  DESTINATION ${SKBUILD_PROJECT_NAME}/configs
  FILES_MATCHING
  PATTERN "*.yaml")
