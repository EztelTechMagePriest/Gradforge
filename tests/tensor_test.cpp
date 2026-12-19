#include "gradforge/tensor.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "gradforge/matmul.hpp"

namespace {

using gradforge::Shape;
using gradforge::Tensor;

static_assert(!std::is_copy_constructible_v<Tensor<float>>);
static_assert(!std::is_copy_assignable_v<Tensor<float>>);
static_assert(std::is_nothrow_move_constructible_v<Tensor<float>>);

TEST(Tensor, RowMajorLayout) {
    Tensor<float> t({2, 3, 4});
    EXPECT_EQ(t.strides(), (std::vector<std::size_t>{12, 4, 1}));
    EXPECT_EQ(t.size(), 24U);
    t.at({1, 2, 3}) = 5.0F;
    EXPECT_EQ(t.data()[23], 5.0F);
    EXPECT_EQ(t.at({0, 0, 0}), 0.0F);
}

TEST(Tensor, RankZeroIsAScalar) {
    const Tensor<double> t(Shape{}, {3.0});
    EXPECT_EQ(t.at({}), 3.0);
}

TEST(Tensor, CloneIsIndependent) {
    Tensor<float> a({2}, {1.0F, 2.0F});
    const Tensor<float> b = a.clone();
    a.at({0}) = 9.0F;
    EXPECT_EQ(b.at({0}), 1.0F);
}

TEST(Tensor, RejectsBadIndices) {
    const Tensor<float> t({2, 3});
    EXPECT_THROW((void)t.at({2, 0}), std::out_of_range);
    EXPECT_THROW((void)t.at({0, 3}), std::out_of_range);  // inside the buffer, wrong row
    EXPECT_THROW((void)t.at({0}), std::out_of_range);
}

TEST(Tensor, RejectsBadShapes) {
    constexpr std::size_t huge = std::numeric_limits<std::size_t>::max();
    // Wraps to 0 without the check, which would allocate nothing and then index out of bounds.
    EXPECT_THROW(Tensor<float>({huge / 2 + 1, 2}), std::length_error);
    EXPECT_THROW(Tensor<float>({huge / 2}), std::length_error);  // fits size_t, not in bytes
    EXPECT_THROW(Tensor<float>({2, 2}, {1.0F}), std::invalid_argument);
}

template <typename T>
Tensor<T> random_matrix(std::size_t rows, std::size_t cols, std::mt19937_64& rng) {
    std::uniform_real_distribution<T> dist(-1, 1);
    Tensor<T> t({rows, cols});
    for (T& v : t.data()) {
        v = dist(rng);
    }
    return t;
}

// Sizes straddle the unroll factor (4) and both tile edges (64 and 512).
TEST(Matmul, KernelsAgree) {
    std::mt19937_64 rng(7);
    const std::vector<Shape> sizes{{1, 1, 1},    {3, 5, 2},    {7, 64, 9},
                                   {5, 67, 513}, {2, 130, 515}, {70, 66, 80}};
    for (const Shape& s : sizes) {
        const auto a = random_matrix<double>(s[0], s[1], rng);
        const auto b = random_matrix<double>(s[1], s[2], rng);
        Tensor<double> naive({s[0], s[2]});
        Tensor<double> ikj({s[0], s[2]});
        Tensor<double> blocked({s[0], s[2]});
        matmul_naive(a, b, naive);
        matmul_ikj(a, b, ikj);
        matmul_blocked(a, b, blocked);
        for (std::size_t i = 0; i < naive.size(); ++i) {
            ASSERT_NEAR(ikj.data()[i], naive.data()[i], 1e-12);
            ASSERT_NEAR(blocked.data()[i], naive.data()[i], 1e-12);
        }
    }
}

TEST(Matmul, AccumulatesIntoOutput) {
    const Tensor<float> a({1, 2}, {1.0F, 2.0F});
    const Tensor<float> b({2, 1}, {3.0F, 4.0F});
    Tensor<float> out({1, 1}, {100.0F});
    matmul_blocked(a, b, out);
    EXPECT_EQ(out.at({0, 0}), 111.0F);
}

TEST(Matmul, RejectsMismatchAndAliasing) {
    Tensor<float> a({2, 2});
    const Tensor<float> b({3, 2});
    Tensor<float> out({2, 2});
    EXPECT_THROW(matmul_blocked(a, b, out), std::invalid_argument);
    EXPECT_THROW(matmul_blocked(a, a, a), std::invalid_argument);
}

}  // namespace
