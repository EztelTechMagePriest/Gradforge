cmake_minimum_required(VERSION 3.25)
project(gradforge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(GRADFORGE_OPENMP "Parallelise matmul with OpenMP" OFF)
option(GRADFORGE_FUZZ "Build only the libFuzzer harnesses (needs Clang)" OFF)

if(GRADFORGE_FUZZ)
  # Compile the parsers directly: they need coverage instrumentation, which the library lacks.
  add_executable(idx_fuzz fuzz/idx_fuzz.cpp src/idx.cpp)
  add_executable(weights_fuzz fuzz/weights_fuzz.cpp
    src/serialize.cpp src/ops.cpp src/tensor.cpp src/matmul.cpp)
  foreach(target idx_fuzz weights_fuzz)
    target_include_directories(${target} PRIVATE include)
    target_compile_options(${target} PRIVATE
      -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
      -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all)
    target_link_options(${target} PRIVATE -fsanitize=fuzzer,address,undefined)
  endforeach()
  return()
endif()

add_library(gradforge
  src/value.cpp src/nn.cpp src/tensor.cpp src/matmul.cpp src/ops.cpp
  src/idx.cpp src/mnist.cpp src/network.cpp src/optim.cpp src/serialize.cpp
  src/inspect.cpp)
target_include_directories(gradforge PUBLIC include)
if(GRADFORGE_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_link_libraries(gradforge PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(moons apps/moons.cpp)
target_link_libraries(moons PRIVATE gradforge)

add_executable(mnist apps/mnist.cpp)
target_link_libraries(mnist PRIVATE gradforge)

add_executable(inspect apps/inspect.cpp)
target_link_libraries(inspect PRIVATE gradforge)

add_executable(bench_matmul bench/matmul.cpp)
target_link_libraries(bench_matmul PRIVATE gradforge)

enable_testing()
include(FetchContent)
# A pinned tarball rather than GIT_REPOSITORY: integrity-checked, and no git needed to build.
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.tar.gz
  URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
  SYSTEM)
set(INSTALL_GTEST OFF)
FetchContent_MakeAvailable(googletest)

add_executable(gradforge_tests
  tests/value_test.cpp tests/nn_test.cpp tests/tensor_test.cpp tests/ops_test.cpp
  tests/idx_test.cpp tests/training_test.cpp tests/inspect_test.cpp)
target_link_libraries(gradforge_tests PRIVATE gradforge GTest::gtest_main)

add_executable(gradcheck_dump tools/gradcheck_dump.cpp)
target_link_libraries(gradcheck_dump PRIVATE gradforge)

# Applied per target so that third-party code is not held to our warning level.
foreach(target gradforge moons mnist inspect bench_matmul gradforge_tests gradcheck_dump)
  target_compile_options(${target} PRIVATE
    -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
endforeach()

include(GoogleTest)
gtest_discover_tests(gradforge_tests)

# The output sits next to the input as .pgm, so this input would be destroyed.
add_test(NAME inspect_keeps_its_input COMMAND inspect weights.pgm)
set_tests_properties(inspect_keeps_its_input PROPERTIES PASS_REGULAR_EXPRESSION "would overwrite")

find_program(POETRY poetry)
if(POETRY)
  # Needs `poetry --project tools install` once beforehand.
  add_test(NAME numpy_gradcheck
    COMMAND ${POETRY} --project ${CMAKE_SOURCE_DIR}/tools run
      python ${CMAKE_SOURCE_DIR}/tools/gradcheck.py $<TARGET_FILE:gradcheck_dump>)
else()
  message(WARNING "poetry not found: the NumPy gradient check will not be part of ctest")
endif()
