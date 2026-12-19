// Network, optimisers and weight files.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gradforge/network.hpp"
#include "gradforge/optim.hpp"
#include "gradforge/serialize.hpp"
#include "temp_dir.hpp"

namespace {

using namespace gradforge;

using Bytes = std::vector<std::uint8_t>;

TEST(Network, HeInitialisation) {
    std::mt19937_64 rng(5);
    const std::array<std::size_t, 4> sizes{784, 128, 64, 10};
    const Network net(sizes, rng);
    ASSERT_EQ(net.parameters().size(), 6U);
    const auto weights = net.parameters()[0].data().data();
    double sum_of_squares = 0.0;
    for (const float w : weights) {
        sum_of_squares += static_cast<double>(w) * static_cast<double>(w);
    }
    EXPECT_NEAR(sum_of_squares / static_cast<double>(weights.size()), 2.0 / 784.0, 5e-5);
    for (const float b : net.parameters()[1].data().data()) {
        EXPECT_EQ(b, 0.0F);
    }
    EXPECT_EQ(net(Var<float>(Tensor<float>({3, 784}))).data().shape(), (Shape{3, 10}));
    const std::array<std::size_t, 2> bad{784, 0};
    EXPECT_THROW(Network(bad, rng), std::invalid_argument);
}

// Worked out by hand, with one hidden neuron that ReLU must silence and a negative output that it
// must leave alone.
TEST(Network, ForwardPassMatchesHandCalculation) {
    std::mt19937_64 rng(0);
    const std::array<std::size_t, 3> sizes{2, 2, 2};
    const Network net(sizes, rng);
    const std::array<std::vector<float>, 4> values{
        {{1, -1, 1, 1}, {-1, -3}, {1, -1, 5, 5}, {0.5F, -0.5F}}};
    for (std::size_t i = 0; i < values.size(); ++i) {
        Var<float> parameter = net.parameters()[i];
        std::ranges::copy(values[i], parameter.mutable_data().begin());
    }
    // (1, 2) -> (3, 1) + bias = (2, -2) -> ReLU (2, 0) -> (2, -2) + bias
    const Var<float> out = net(Var<float>(Tensor<float>({1, 2}, {1, 2})));
    EXPECT_FLOAT_EQ(out.data().at({0, 0}), 2.5F);
    EXPECT_FLOAT_EQ(out.data().at({0, 1}), -2.5F);
}

Var<float> parameter_with_gradient(float value, float gradient) {
    Var<float> p(Tensor<float>({1}, {value}), true);
    p.backward(Tensor<float>({1}, {gradient}));
    return p;
}

TEST(Optimizers, SgdMomentumAccumulatesVelocity) {
    const Var<float> p = parameter_with_gradient(1.0F, 2.0F);
    Sgd sgd({p}, 0.1F, 0.5F);
    sgd.step();  // v = 2
    EXPECT_FLOAT_EQ(p.data().at({0}), 0.8F);
    sgd.step();  // v = 0.5 * 2 + 2 = 3
    EXPECT_FLOAT_EQ(p.data().at({0}), 0.5F);
    sgd.zero_grad();
    EXPECT_EQ(p.grad().at({0}), 0.0F);
}

// With a constant gradient both corrected averages are exact, so every step is lr * sign(g)
// whatever the gradient's scale. Without bias correction the first step would be 3.2 * lr.
TEST(Optimizers, AdamStepIsScaleFreeAndBiasCorrected) {
    for (const float gradient : {1e-3F, 1.0F, -500.0F}) {
        const Var<float> p = parameter_with_gradient(0.0F, gradient);
        Adam adam({p}, 0.01F);
        for (int step = 1; step <= 5; ++step) {
            adam.step();
            EXPECT_NEAR(p.data().at({0}), -std::copysign(0.01F, gradient) * static_cast<float>(step),
                        2e-6F);
        }
    }
}

// A constant gradient hides the averaging, so this one changes: 1, then 3.
// Step 2: mean = 0.39 / 0.19, variance = 0.009999 / 0.001999, step = 0.1 * mean / sqrt(variance).
TEST(Optimizers, AdamAveragesChangingGradients) {
    Var<float> p = parameter_with_gradient(0.0F, 1.0F);
    Adam adam({p}, 0.1F);
    adam.step();
    EXPECT_NEAR(p.data().at({0}), -0.1F, 1e-6F);
    p.zero_grad();
    p.backward(Tensor<float>({1}, {3.0F}));
    adam.step();
    EXPECT_NEAR(p.data().at({0}), -0.1917781F, 1e-5F);
}

TEST(Weights, Crc32MatchesStandardCheckValue) {
    constexpr std::string_view text = "123456789";
    EXPECT_EQ(crc32(Bytes(text.begin(), text.end())), 0xCBF43926U);
}

std::vector<Var<float>> sample_parameters() {
    return {Var<float>(Tensor<float>({2, 2}, {1.5F, -2.0F, 0.0F, 1e-30F}), true),
            Var<float>(Tensor<float>({3}, {7.0F, 8.0F, 9.0F}), true)};
}

class WeightFiles : public TempDirTest {};

TEST_F(WeightFiles, RoundTrip) {
    const auto path = dir_ / "weights.gfw";
    const auto saved = sample_parameters();
    ASSERT_FALSE(save_weights(path, saved));
    const std::vector<Var<float>> loaded{Var<float>(Tensor<float>({2, 2}), true),
                                         Var<float>(Tensor<float>({3}), true)};
    const auto error = load_weights(path, loaded);
    ASSERT_FALSE(error) << error->message;
    for (std::size_t i = 0; i < saved.size(); ++i) {
        EXPECT_TRUE(std::ranges::equal(saved[i].data().data(), loaded[i].data().data()));
    }

    // Same element count, different shape: must fail without touching the target.
    const std::vector<Var<float>> other{Var<float>(Tensor<float>({4}), true),
                                        Var<float>(Tensor<float>({3}), true)};
    EXPECT_TRUE(load_weights(path, other));
    EXPECT_EQ(other[1].data().at({0}), 0.0F);
    std::filesystem::remove(path);
    EXPECT_TRUE(load_weights(path, loaded));
}

TEST_F(WeightFiles, DivergedWeightsDoNotReplaceGoodOnes) {
    const auto path = dir_ / "weights.gfw";
    ASSERT_FALSE(save_weights(path, sample_parameters()));
    std::vector<Var<float>> parameters = sample_parameters();
    parameters[0].mutable_data()[0] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(save_weights(path, parameters));
    ASSERT_FALSE(load_weights(path, parameters));
    EXPECT_EQ(parameters[0].data().at({0, 0}), 1.5F);
}

TEST(Weights, TensorCountIsLimited) {
    const std::vector<Var<float>> scalars(4097, Var<float>(Tensor<float>(Shape{})));
    EXPECT_TRUE(decode_weights(encode_weights(std::span(scalars).first(4096))));
    EXPECT_FALSE(decode_weights(encode_weights(scalars)));
}

TEST(Weights, EveryFlippedByteAndTruncationIsRejected) {
    const Bytes good = encode_weights(sample_parameters());
    ASSERT_TRUE(decode_weights(good));
    for (std::size_t i = 0; i < good.size(); ++i) {
        Bytes bad = good;
        bad[i] ^= 0x40U;
        EXPECT_FALSE(decode_weights(bad)) << "flipped byte " << i;
        EXPECT_FALSE(decode_weights(std::span(good).first(i))) << "truncated to " << i;
    }
}

// The checksum is recomputed here, so only the structural checks stand in the way.
TEST(Weights, MaliciousFilesWithValidChecksumAreRejected) {
    const Bytes good = encode_weights(sample_parameters());
    const auto forge = [&](std::size_t offset, const Bytes& patch, std::size_t length) {
        Bytes bytes(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(length));
        std::ranges::copy(patch, bytes.begin() + static_cast<std::ptrdiff_t>(offset));
        const std::uint32_t crc = crc32(bytes);
        for (const unsigned shift : {0U, 8U, 16U, 24U}) {
            bytes.push_back(static_cast<std::uint8_t>(crc >> shift));
        }
        return bytes;
    };
    const std::size_t body = good.size() - 4;
    const Bytes ones(8, 0xFF);
    EXPECT_TRUE(decode_weights(forge(0, {}, body)));
    EXPECT_FALSE(decode_weights(forge(4, {2}, body)));                       // version
    EXPECT_FALSE(decode_weights(forge(8, {1}, body)));                       // trailing tensor
    EXPECT_FALSE(decode_weights(forge(8, {3}, body)));                       // missing tensor
    EXPECT_FALSE(decode_weights(forge(12, {0xFF, 0xFF, 0xFF, 0xFF}, body)));  // rank
    EXPECT_FALSE(decode_weights(forge(16, ones, body)));                     // huge dimension
    EXPECT_FALSE(decode_weights(forge(16, Bytes(8, 0), body)));              // zero dimension
    // 2^62 * 4 elements wraps to 0.
    EXPECT_FALSE(decode_weights(forge(16, {0, 0, 0, 0, 0, 0, 0, 0x40, 4}, body)));
    EXPECT_FALSE(decode_weights(forge(32, {0, 0, 0xC0, 0x7F}, body)));  // NaN weight
    EXPECT_FALSE(decode_weights(forge(32, {0, 0, 0x80, 0x7F}, body)));  // infinite weight
    for (std::size_t length = 4; length < body; ++length) {
        EXPECT_FALSE(decode_weights(forge(0, {}, length))) << length;
    }
}

}  // namespace
