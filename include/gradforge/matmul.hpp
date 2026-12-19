#pragma once

#include <concepts>

#include "gradforge/tensor.hpp"

// Matrix product kernels, all computing out += a * b. Accumulating is what backward passes need,
// and a fresh zeroed `out` gives the plain product. All throw std::invalid_argument on mismatched
// shapes or if `out` is also an input.
namespace gradforge {

// i-j-k order: the textbook definition. Walks b down a column, touching a new cache line per step.
template <std::floating_point T>
void matmul_naive(const Tensor<T>& a, const Tensor<T>& b, Tensor<T>& out);

// i-k-j order: the same arithmetic with every inner access sequential, so it vectorises.
template <std::floating_point T>
void matmul_ikj(const Tensor<T>& a, const Tensor<T>& b, Tensor<T>& out);

// i-k-j over cache-sized tiles of b, consuming four rows of b per pass. Used by the engine.
// Parallel over rows of a when built with GRADFORGE_OPENMP.
template <std::floating_point T>
void matmul_blocked(const Tensor<T>& a, const Tensor<T>& b, Tensor<T>& out);

}  // namespace gradforge
