cmake_minimum_required(VERSION 3.10)
set(CMAKE_CXX_COMPILER /home/juanchuletas/Documents/Development/sycl_workspace/llvm/build/bin/clang++)
project(BenchmarkBatchedJointCuda)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED YES)
set(FUNLIB_SYCL_TARGETS spir64,nvidia_gpu_sm_89)

set(FUNLIB_DIR ${CMAKE_SOURCE_DIR}/../../install)
add_library(funlib_batched_joint_cuda STATIC IMPORTED GLOBAL)
set_target_properties(funlib_batched_joint_cuda PROPERTIES
    IMPORTED_LOCATION ${FUNLIB_DIR}/lib/libfunlib.a
    INTERFACE_INCLUDE_DIRECTORIES ${FUNLIB_DIR}/include)

find_package(OpenCL REQUIRED)

add_executable(benchmark_batched_joint_cuda benchmark_batched_joint_cuda.cpp)
target_link_libraries(benchmark_batched_joint_cuda PRIVATE
    funlib_batched_joint_cuda OpenCL::OpenCL GL)
target_compile_options(benchmark_batched_joint_cuda PRIVATE
    -fsycl -fsycl-targets=${FUNLIB_SYCL_TARGETS})
target_link_options(benchmark_batched_joint_cuda PRIVATE
    -fsycl -fsycl-targets=${FUNLIB_SYCL_TARGETS})
