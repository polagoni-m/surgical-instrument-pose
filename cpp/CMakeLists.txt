cmake_minimum_required(VERSION 3.20)
project(sipose_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Path to an extracted ONNX Runtime release (contains include/ and lib/).
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime install prefix")
option(SIPOSE_BUILD_TESTS "Build unit tests" ON)
set(SIPOSE_FIXTURE_DIR "" CACHE PATH "Directory with model/frame fixtures for the parity test")

# -ffp-contract=off: no fused multiply-add, so the float32 resize matches NumPy bit-for-bit.
add_compile_options(-Wall -Wextra -ffp-contract=off)

# ---- core: preprocessing + decoding, no ONNX Runtime dependency
add_library(sipose_core src/core.cpp)
target_include_directories(sipose_core PUBLIC include PRIVATE third_party)
set_source_files_properties(src/core.cpp PROPERTIES COMPILE_OPTIONS "-Wno-missing-field-initializers;-Wno-unused-function")

# ---- engine: ONNX Runtime session wrapper
find_path(ORT_INCLUDE onnxruntime_cxx_api.h HINTS ${ONNXRUNTIME_ROOT}/include ${ONNXRUNTIME_ROOT}/include/onnxruntime)
find_library(ORT_LIB onnxruntime HINTS ${ONNXRUNTIME_ROOT}/lib)
if(NOT ORT_INCLUDE OR NOT ORT_LIB)
  message(FATAL_ERROR "ONNX Runtime not found; pass -DONNXRUNTIME_ROOT=<extracted release>")
endif()
add_library(sipose_engine src/engine.cpp)
target_include_directories(sipose_engine PUBLIC include ${ORT_INCLUDE})
target_link_libraries(sipose_engine PUBLIC sipose_core ${ORT_LIB})
set_target_properties(sipose_engine PROPERTIES INTERFACE_LINK_OPTIONS "-Wl,-rpath,${ONNXRUNTIME_ROOT}/lib")

add_executable(sipose_cli apps/sipose_cli.cpp)
target_link_libraries(sipose_cli PRIVATE sipose_engine)
add_executable(sipose_bench apps/sipose_bench.cpp)
target_link_libraries(sipose_bench PRIVATE sipose_engine)
add_executable(sipose_eval apps/sipose_eval.cpp)
target_link_libraries(sipose_eval PRIVATE sipose_engine)

if(SIPOSE_BUILD_TESTS)
  enable_testing()
  find_package(GTest QUIET)
  if(NOT GTest_FOUND)
    include(FetchContent)
    FetchContent_Declare(googletest URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
  endif()
  add_executable(test_core tests/test_core.cpp)
  target_link_libraries(test_core PRIVATE sipose_core GTest::gtest_main)
  add_executable(test_engine tests/test_engine.cpp)
  target_link_libraries(test_engine PRIVATE sipose_engine GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(test_core)
  gtest_discover_tests(test_engine PROPERTIES ENVIRONMENT "SIPOSE_FIXTURE_DIR=${SIPOSE_FIXTURE_DIR}")
endif()
