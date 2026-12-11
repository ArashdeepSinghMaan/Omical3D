cmake_minimum_required(VERSION 3.16)
project(omnical3d_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")

add_library(omnical_sgm SHARED src/sgm.cpp)

add_library(omnical_geometry INTERFACE)
target_include_directories(omnical_geometry INTERFACE include)

enable_testing()
add_executable(test_geometry tests/test_geometry.cpp)
target_link_libraries(test_geometry PRIVATE omnical_geometry)
add_test(NAME geometry COMMAND test_geometry)
