#include "gradforge/matmul.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gradforge {

namespace {

// Tile of b that stays in L2 while every row of a passes over it: 64 * 512 floats = 128 KiB.
constexpr std::size_t kTileInner = 64;
constexpr std::size_t kTileCols = 512;

struct Dims {
    std::size_t rows;
    std::size_t inner;
    std::size_t cols;
};

template <typename T>
Dims check(const Tensor<T>& a, const Tensor<T>& b, const Tensor<T>& out) {
    if (a.rank() != 2 || b.rank() != 2 || out.rank() != 2 || a.shape()[1] != b.shape()[0] ||
        out.shape()[0] != a.shape()[0] || out.shape()[1] != b.shape()[1]) {
        throw std::invalid_argument("matmul: incompatible shapes");
    }
    // The kernels promise the compiler that out does not alias the inputs (__restrict).
    if (&out == &a || &out == &b) {
        throw std::invalid_argument("matmul: output must not be an input");
    }
    return {a.shape()[0], a.shape()[1], b.shape()[1]};
}

// __restrict is what allows vectorising without a runtime overlap check on every inner loop. It
// has to be on function parameters: GCC ignored it on local pointers, which made this 5x slower.
template <typename T>
void ikj_rows(const T* __restrict a, const T* __restrict b, T* __restrict out, Dims d) {
    for (std::size_t i = 0; i < d.rows; ++i) {
        for (std::size_t k = 0; k < d.inner; ++k) {
            const T a_ik = a[i * d.inner + k];
            for (std::size_t j = 0; j < d.cols; ++j) {
                out[i * d.cols + j] += a_ik * b[k * d.cols + j];
            }
        }
    }
}

template <typename T>
void blocked_rows(const T* __restrict a, const T* __restrict b, T* __restrict out, Dims d) {
    for (std::size_t k0 = 0; k0 < d.inner; k0 += kTileInner) {
        const std::size_t k1 = std::min(k0 + kTileInner, d.inner);
        for (std::size_t j0 = 0; j0 < d.cols; j0 += kTileCols) {
            const std::size_t j1 = std::min(j0 + kTileCols, d.cols);
            for (std::size_t i = 0; i < d.rows; ++i) {
                const T* a_row = a + i * d.inner;
                T* out_row = out + i * d.cols;
                std::size_t k = k0;
                // Four rows of b per pass: one load and store of out_row[j] then serves four
                // multiply-adds instead of one, and those memory operations are the bottleneck.
                for (; k + 4 <= k1; k += 4) {
                    const T a0 = a_row[k];
                    const T a1 = a_row[k + 1];
                    const T a2 = a_row[k + 2];
                    const T a3 = a_row[k + 3];
                    const T* b0 = b + k * d.cols;
                    const T* b1 = b0 + d.cols;
                    const T* b2 = b1 + d.cols;
                    const T* b3 = b2 + d.cols;
                    for (std::size_t j = j0; j < j1; ++j) {
                        out_row[j] += a0 * b0[j] + a1 * b1[j] + a2 * b2[j] + a3 * b3[j];
                    }
                }
                for (; k < k1; ++k) {
                    const T a0 = a_row[k];
                    const T* b0 = b + k * d.cols;
                    for (std::size_t j = j0; j < j1; ++j) {
                        out_row[j] += a0 * b0[j];
                    }
                }
            }
        }
    }
}

}  // namespace

template <std::floating_point T>
void matmul_naive(const Tensor<T>& a, const Tensor<T>& b, Tensor<T>& out) {
    const Dims d = check(a, b, out);
    const T* pa = a.data().data();
    const T* pb = b.data().data();
    T* po = out.data().data();
    for (std::size_t i = 0; i < d.rows; ++i) {
        for (std::size_t j = 0; j < d.cols; ++j) {
            T sum = 0;
            for (std::size_t k = 0; k < d.inner; ++k) {
                sum += pa[i * d.inner + k] * pb[k * d.cols + j];
            }
            po[i * d.cols + j] += sum;
        }
    }
}

template <std::floating_point T>
void matmul_ikj(const Tensor<T>& a, const Tensor<T>& b, Tensor<T>& out) {
    const Dims d = check(a, b, out);
    ikj_rows(a.data().data(), b.data().data(), out.data().data(), d);
}

template <std::floating_point T>
void matmul_blocked(const Tensor<T>& a, const Tensor<T>& b, Tensor<T>& out) {
    const Dims d = check(a, b, out);
    const T* pa = a.data().data();
    const T* pb = b.data().data();
    T* po = out.data().data();
#ifdef _OPENMP
    // Below this many multiply-adds, waking the threads costs more than they save.
    constexpr std::size_t kParallelThreshold = std::size_t{1} << 18;
    if (d.rows > 1 && d.rows * d.inner * d.cols >= kParallelThreshold) {
        // Each output row belongs to exactly one thread: no races, and results that do not depend
        // on the thread count.
        const auto threads = static_cast<std::size_t>(omp_get_max_threads());
        const std::size_t chunk = (d.rows + threads - 1) / threads;
#pragma omp parallel for schedule(static)
        for (std::size_t begin = 0; begin < d.rows; begin += chunk) {
            const std::size_t rows = std::min(chunk, d.rows - begin);
            blocked_rows(pa + begin * d.inner, pb, po + begin * d.cols, {rows, d.inner, d.cols});
        }
        return;
    }
#endif
    blocked_rows(pa, pb, po, d);
}

template void matmul_naive(const Tensor<float>&, const Tensor<float>&, Tensor<float>&);
template void matmul_naive(const Tensor<double>&, const Tensor<double>&, Tensor<double>&);
template void matmul_ikj(const Tensor<float>&, const Tensor<float>&, Tensor<float>&);
template void matmul_ikj(const Tensor<double>&, const Tensor<double>&, Tensor<double>&);
template void matmul_blocked(const Tensor<float>&, const Tensor<float>&, Tensor<float>&);
template void matmul_blocked(const Tensor<double>&, const Tensor<double>&, Tensor<double>&);

}  // namespace gradforge
