#include <funlib/funlib.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iomanip>
#include <iostream>
#include <vector>

double median_kernel_time(const std::function<void(sycl::event &)> &operation) {
  constexpr std::size_t warmups = 5;
  constexpr std::size_t repetitions = 21;

  for (std::size_t i = 0; i < warmups; ++i) {
    sycl::event event;
    operation(event);
    event.wait();
  }

  std::vector<double> times;
  times.reserve(repetitions);
  for (std::size_t i = 0; i < repetitions; ++i) {
    sycl::event event;
    operation(event);
    event.wait();
    const auto start = event.get_profiling_info<
        sycl::info::event_profiling::command_start>();
    const auto end = event.get_profiling_info<
        sycl::info::event_profiling::command_end>();
    times.push_back(static_cast<double>(end - start) / 1.0e6);
  }

  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

double gflops(std::size_t batch, std::size_t M, std::size_t K,
              std::size_t N, double milliseconds) {
  const double operations = 2.0 * batch * M * K * N;
  return operations / (milliseconds / 1000.0) / 1.0e9;
}

double benchmark(std::size_t batch, std::size_t M, std::size_t K,
                 std::size_t N, const flib::Tensor<float> &A,
                 const flib::Tensor<float> &B, sycl::queue queue) {
  return median_kernel_time([&](sycl::event &event) {
    auto C = flib::tensor_operations::gemm_batched(
        A, B.transpose(), queue, &event);
    (void)C;
  });
}

std::vector<float> reference_gemm(std::size_t batch, std::size_t M,
                                  std::size_t K, std::size_t N,
                                  const std::vector<float> &hostA,
                                  const std::vector<float> &hostB) {
  std::vector<float> reference(batch * M * N, 0.0f);
  for (std::size_t b = 0; b < batch; ++b) {
    for (std::size_t m = 0; m < M; ++m) {
      for (std::size_t n = 0; n < N; ++n) {
        float sum = 0.0f;
        for (std::size_t k = 0; k < K; ++k) {
          sum += hostA[b * M * K + m * K + k] *
                 hostB[b * N * K + n * K + k];
        }
        reference[b * M * N + m * N + n] = sum;
      }
    }
  }
  return reference;
}

double maximum_error(const std::vector<float> &actual,
                     const std::vector<float> &reference) {
  double error = 0.0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    error = std::max(error, static_cast<double>(std::abs(
                             actual[i] - reference[i])));
  }
  return error;
}

int main() {
  flib::sycl_handler::register_queue("cuda", flib::device::GPU,
                                     flib::vendor::NVIDIA,
                                     flib::backend::CUDA, true);
  sycl::queue queue = flib::sycl_handler::get_queue("cuda");
  flib::sycl_handler::get_device_info("cuda");

  constexpr std::size_t batch = 8;
  constexpr std::size_t M = 128;
  constexpr std::size_t K = 256;
  constexpr std::size_t N = 512;

  std::vector<float> hostA(batch * M * K);
  std::vector<float> hostB(batch * N * K);
  for (std::size_t i = 0; i < hostA.size(); ++i) {
    hostA[i] = static_cast<float>(static_cast<int>(i % 7) - 3) / 7.0f;
  }
  for (std::size_t i = 0; i < hostB.size(); ++i) {
    hostB[i] = static_cast<float>(static_cast<int>(i % 5) - 2) / 5.0f;
  }

  flib::Tensor<float> A({batch, M, K}, queue);
  flib::Tensor<float> B({batch, N, K}, queue);
  A.copy_from(hostA.data(), queue).wait();
  B.copy_from(hostB.data(), queue).wait();

  const std::vector<float> reference =
      reference_gemm(batch, M, K, N, hostA, hostB);

  // Run the regular API path while joint-matrix dispatch is disabled.
  const double regular_ms = benchmark(batch, M, K, N, A, B, queue);

  // Enable joint-matrix dispatch through the public handler API.
  flib::sycl_handler::enable_joint_matrix("cuda");
  const double joint_ms = benchmark(batch, M, K, N, A, B, queue);

  auto joint_output = flib::tensor_operations::gemm_batched(
      A, B.transpose(), queue);
  const double error = maximum_error(joint_output.to_host(queue), reference);

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "Batch  M x K x N   Regular ms   Joint ms   Joint GFLOPS   Speedup\n";
  std::cout << batch << "      " << M << "x" << K << "x" << N << "      "
            << regular_ms << "       " << joint_ms << "       "
            << gflops(batch, M, K, N, joint_ms) << "       "
            << regular_ms / joint_ms << '\n';
  std::cout << "Joint maximum absolute error: " << error << '\n';
  constexpr double tolerance = 1.0e-2;
  std::cout << "Numerical check: "
            << (error <= tolerance ? "PASS" : "FAIL") << " (tolerance "
            << tolerance << ")\n";

  return error <= tolerance ? 0 : 1;
}
