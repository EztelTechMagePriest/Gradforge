// Compares the matmul kernels. Use the release preset; debug timings mean nothing.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "gradforge/matmul.hpp"

namespace {

using gradforge::Shape;
using gradforge::Tensor;

using Kernel = void (*)(const Tensor<float>&, const Tensor<float>&, Tensor<float>&);

Tensor<float> random_matrix(std::size_t rows, std::size_t cols, std::mt19937_64& rng) {
    std::uniform_real_distribution<float> dist(-1, 1);
    Tensor<float> t({rows, cols});
    std::ranges::generate(t.data(), [&] { return dist(rng); });
    return t;
}

// Best of several runs: interference from the rest of the system only ever adds time.
double best_seconds(Kernel kernel, const Tensor<float>& a, const Tensor<float>& b) {
    using Clock = std::chrono::steady_clock;
    Tensor<float> out({a.shape()[0], b.shape()[1]});
    double best = std::numeric_limits<double>::infinity();
    double total = 0.0;
    for (int run = 0; run < 3 || total < 0.3; ++run) {
        const auto start = Clock::now();
        kernel(a, b, out);
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        best = std::min(best, seconds);
        total += seconds;
    }
    return best;
}

}  // namespace

int main() {
    std::mt19937_64 rng(1);
    // The first row is the hottest product in the MNIST model: a batch through layer one.
    const std::vector<Shape> sizes{
        {64, 784, 128}, {128, 128, 128}, {256, 256, 256}, {512, 512, 512}, {1024, 1024, 1024}};

    std::printf("GFLOP/s, float, best run\n");
    std::printf("%-16s %8s %8s %8s %10s\n", "size", "i-j-k", "i-k-j", "blocked", "speedup");
    for (const Shape& s : sizes) {
        const auto a = random_matrix(s[0], s[1], rng);
        const auto b = random_matrix(s[1], s[2], rng);
        const double gflop = 2e-9 * static_cast<double>(s[0] * s[1] * s[2]);
        const double naive = best_seconds(gradforge::matmul_naive<float>, a, b);
        const double ikj = best_seconds(gradforge::matmul_ikj<float>, a, b);
        const double blocked = best_seconds(gradforge::matmul_blocked<float>, a, b);
        char label[64];
        std::snprintf(label, sizeof label, "%zux%zux%zu", s[0], s[1], s[2]);
        std::printf("%-16s %8.1f %8.1f %8.1f %9.1fx\n", label, gflop / naive, gflop / ikj,
                    gflop / blocked, naive / blocked);
    }
}
