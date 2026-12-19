#include "gradforge/nn.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using gradforge::Activation;
using gradforge::MLP;
using gradforge::Value;

TEST(MLP, ParameterCount) {
    std::mt19937_64 rng(1);
    const std::array<std::size_t, 4> sizes{2, 16, 16, 1};
    EXPECT_EQ(MLP(sizes, Activation::Relu, rng).parameters().size(), 337U);
}

TEST(MLP, RejectsBadShapes) {
    std::mt19937_64 rng(1);
    const std::array<std::size_t, 1> too_few{2};
    const std::array<std::size_t, 3> zero_width{2, 0, 1};
    const std::array<std::size_t, 2> valid{2, 1};
    EXPECT_THROW(MLP(too_few, Activation::Relu, rng), std::invalid_argument);
    EXPECT_THROW(MLP(zero_width, Activation::Relu, rng), std::invalid_argument);

    const MLP net(valid, Activation::Relu, rng);
    const std::vector<Value> wrong_input{1.0, 2.0, 3.0};
    EXPECT_THROW((void)net(wrong_input), std::invalid_argument);
}

// XOR is not linearly separable, so this only converges if gradients reach the hidden layer.
TEST(MLP, LearnsXor) {
    constexpr std::array<std::array<double, 3>, 4> data{
        {{0, 0, -1}, {0, 1, 1}, {1, 0, 1}, {1, 1, -1}}};
    std::mt19937_64 rng(42);
    const std::array<std::size_t, 3> sizes{2, 8, 1};
    const MLP net(sizes, Activation::Tanh, rng);
    std::vector<Value> parameters = net.parameters();

    double final_loss = 0.0;
    for (int step = 0; step < 500; ++step) {
        Value loss(0.0);
        for (const auto& [a, b, target] : data) {
            const std::vector<Value> x{a, b};
            loss = loss + pow(net(x).front() - target, 2.0);
        }
        loss = loss / 4.0;
        gradforge::zero_grad(parameters);
        loss.backward();
        gradforge::sgd_step(parameters, 0.1);
        final_loss = loss.data();
    }
    EXPECT_LT(final_loss, 0.01);
}

}  // namespace
