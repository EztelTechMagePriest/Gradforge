// Derivatives are checked against NumPy by tools/gradcheck.py. These tests cover what that cannot:
// numerics at extremes, error handling, and graph behaviour.

#include "gradforge/ops.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using gradforge::Shape;
using gradforge::Tensor;
using gradforge::Var;

using Targets = std::vector<std::size_t>;

TEST(Ops, LogSoftmaxSurvivesExtremeLogits) {
    // exp(1000) overflows even double, so the textbook formula gives inf/inf = NaN here.
    Var<float> x(Tensor<float>({2, 2}, {1000.0F, 1001.0F, -1000.0F, 1000.0F}), true);
    Var<float> y = log_softmax(x);
    EXPECT_NEAR(y.data().at({0, 0}), -1.3132617F, 1e-6F);
    EXPECT_NEAR(y.data().at({0, 1}), -0.3132617F, 1e-6F);
    EXPECT_EQ(y.data().at({1, 0}), -2000.0F);
    EXPECT_EQ(y.data().at({1, 1}), 0.0F);

    mean(nll(y, Targets{0, 0})).backward();
    for (const float g : x.grad().data()) {
        EXPECT_TRUE(std::isfinite(g));
    }
}

TEST(Ops, CrossEntropyGradientIsSoftmaxMinusOneHot) {
    Var<double> x(Tensor<double>({1, 2}, {0.0, 0.0}), true);
    mean(nll(log_softmax(x), Targets{1})).backward();
    EXPECT_DOUBLE_EQ(x.grad().at({0, 0}), 0.5);
    EXPECT_DOUBLE_EQ(x.grad().at({0, 1}), -0.5);
}

TEST(Ops, RejectBadInput) {
    const Var<float> m(Tensor<float>({2, 3}), true);
    const Var<float> v(Tensor<float>({2}), true);
    EXPECT_THROW((void)(m + v), std::invalid_argument);
    EXPECT_THROW((void)matmul(m, m), std::invalid_argument);
    EXPECT_THROW((void)matmul(m, v), std::invalid_argument);
    EXPECT_THROW((void)log_softmax(v), std::invalid_argument);
    EXPECT_THROW((void)nll(m, Targets{0}), std::invalid_argument);
    EXPECT_THROW((void)nll(m, Targets{0, 3}), std::out_of_range);
    EXPECT_THROW((void)mean(Var<float>(Tensor<float>({0, 3}))), std::invalid_argument);
}

TEST(Var, BackwardPreconditions) {
    Var<float> vector(Tensor<float>({2}), true);
    EXPECT_THROW(vector.backward(), std::logic_error);
    EXPECT_THROW(vector.backward(Tensor<float>({3})), std::invalid_argument);
    EXPECT_THROW(mean(Var<float>(Tensor<float>({2}))).backward(), std::logic_error);
}

TEST(Var, SkipsGradientsNobodyAskedFor) {
    const Var<float> input(Tensor<float>({1, 2}, {1.0F, 2.0F}));
    const Var<float> weight(Tensor<float>({2, 1}, {3.0F, 4.0F}), true);
    mean(matmul(input, weight)).backward();
    EXPECT_EQ(input.grad().size(), 0U);
    EXPECT_EQ(weight.grad().at({1, 0}), 2.0F);
}

TEST(Var, RepeatedBackwardAccumulatesOnlyInLeaves) {
    Var<double> x(Tensor<double>({2}, {1.0, 2.0}), true);
    const Var<double> mid = x + x;
    Var<double> loss = mean(mid);
    loss.backward();
    loss.backward();
    EXPECT_DOUBLE_EQ(mid.grad().at({0}), 0.5);
    EXPECT_DOUBLE_EQ(x.grad().at({0}), 2.0);
    x.zero_grad();
    loss.backward();
    EXPECT_DOUBLE_EQ(x.grad().at({0}), 1.0);
}

TEST(Var, DeepGraphNeitherOverflowsForwardNorOnDestruction) {
    const Var<float> x(Tensor<float>({1}, {1.0F}), true);
    {
        Var<float> y = x;
        for (int i = 0; i < 100'000; ++i) {
            y = relu(y);
        }
        y.backward();
    }
    EXPECT_EQ(x.grad().at({0}), 1.0F);
}

// Every op together, in the arrangement Phase 3 uses for MNIST.
TEST(Var, LearnsXor) {
    std::mt19937_64 rng(3);
    std::normal_distribution<float> normal;
    const auto parameter = [&](Shape shape, float scale) {
        Tensor<float> t(std::move(shape));
        for (float& v : t.data()) {
            v = scale * normal(rng);
        }
        return Var<float>(std::move(t), true);
    };
    std::vector<Var<float>> params{parameter({2, 16}, 1.0F), parameter({16}, 0.0F),
                                   parameter({16, 2}, 0.35F), parameter({2}, 0.0F)};
    const Var<float> x(Tensor<float>({4, 2}, {0, 0, 0, 1, 1, 0, 1, 1}));
    const Targets labels{0, 1, 1, 0};

    float final_loss = 0.0F;
    for (int step = 0; step < 300; ++step) {
        const Var<float> hidden = relu(matmul(x, params[0]) + params[1]);
        Var<float> loss = mean(nll(log_softmax(matmul(hidden, params[2]) + params[3]), labels));
        for (Var<float>& p : params) {
            p.zero_grad();
        }
        loss.backward();
        for (Var<float>& p : params) {
            const auto grad = p.grad().data();
            const auto data = p.mutable_data();
            for (std::size_t i = 0; i < data.size(); ++i) {
                data[i] -= 0.5F * grad[i];
            }
        }
        final_loss = loss.data().at({});
    }
    EXPECT_LT(final_loss, 0.02F);
}

}  // namespace
