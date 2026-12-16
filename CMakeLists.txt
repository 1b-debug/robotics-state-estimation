cmake_minimum_required(VERSION 3.24)
project(robotics_estimation LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(FetchContent)
FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
    SOURCE_SUBDIR header_only)
FetchContent_Declare(googletest
    URL https://codeload.github.com/google/googletest/tar.gz/refs/tags/v1.15.2
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926)
set(BUILD_GMOCK OFF CACHE BOOL "")
set(INSTALL_GTEST OFF CACHE BOOL "")
FetchContent_MakeAvailable(eigen googletest)
add_library(estimation SHARED cpp/filter.cpp)
target_include_directories(estimation PRIVATE ${eigen_SOURCE_DIR})
set_target_properties(estimation PROPERTIES PREFIX "")
enable_testing()
add_executable(check_filter cpp/check.cpp)
target_link_libraries(check_filter PRIVATE estimation GTest::gtest_main)
add_test(NAME numerics COMMAND check_filter)
