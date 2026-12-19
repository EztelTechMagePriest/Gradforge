// Evaluation and visualisation of a trained classifier.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "gradforge/inspect.hpp"

namespace {

using namespace gradforge;

// Classifies an image as the index of its brightest pixel among the first ten.
Network first_ten_pixels(float scale) {
    std::mt19937_64 rng(0);
    const std::array<std::size_t, 2> sizes{kMnistPixels, kMnistClasses};
    Network net(sizes, rng);
    Var<float> weight = net.parameters()[0];
    std::ranges::fill(weight.mutable_data(), 0.0F);
    for (std::size_t c = 0; c < kMnistClasses; ++c) {
        weight.mutable_data()[c * kMnistClasses + c] = scale;
    }
    return net;
}

// 300 images, so that the last batch is a partial one.
MnistSet one_hot_set() {
    MnistSet set{std::vector<std::uint8_t>(300 * kMnistPixels), std::vector<std::size_t>(300)};
    for (std::size_t i = 0; i < 300; ++i) {
        set.labels[i] = i % kMnistClasses;
        set.pixels[i * kMnistPixels + i % kMnistClasses] = 255;
    }
    return set;
}

TEST(Inspect, PredictsEveryImageInOrder) {
    MnistSet set = one_hot_set();
    set.labels[299] = 4;  // the image shows a 9
    const auto result = predict(first_ten_pixels(5.0F), set);
    ASSERT_TRUE(result);
    ASSERT_EQ(result.value().size(), 300U);
    for (std::size_t i = 0; i < 300; ++i) {
        EXPECT_EQ(result.value()[i].index, i);
        EXPECT_EQ(result.value()[i].truth, set.labels[i]);
        EXPECT_EQ(result.value()[i].predicted, i % kMnistClasses);
        // log(e^5 / (e^5 + 9))
        EXPECT_NEAR(result.value()[i].log_confidence, -0.058874F, 1e-5F);
    }
}

TEST(Inspect, ReportsNonFiniteOutput) {
    const auto result =
        predict(first_ten_pixels(std::numeric_limits<float>::infinity()), one_hot_set());
    EXPECT_FALSE(result);
}

TEST(Inspect, ConfusionMatrixIsTruthByPrediction) {
    const std::array<Prediction, 4> predictions{
        {{0, 3, 5, -0.1F}, {1, 3, 5, -0.2F}, {2, 3, 3, -0.1F}, {3, 5, 3, -0.1F}}};
    const ConfusionMatrix counts = confusion_matrix(predictions);
    EXPECT_EQ(counts[3][5], 2U);
    EXPECT_EQ(counts[3][3], 1U);
    EXPECT_EQ(counts[5][3], 1U);
    EXPECT_EQ(counts[5][5], 0U);
}

TEST(Inspect, MostConfidentErrorsFirst) {
    const std::array<Prediction, 5> predictions{{{0, 1, 2, -0.5F},
                                                 {1, 1, 1, -0.01F},  // confident but right
                                                 {2, 1, 2, -0.1F},
                                                 {3, 1, 2, -0.9F},
                                                 {4, 1, 2, -0.1F}}};
    const auto indices = [&](std::size_t count) {
        std::vector<std::size_t> out;
        for (const Prediction& p : most_confident_errors(predictions, count)) {
            out.push_back(p.index);
        }
        return out;
    };
    EXPECT_EQ(indices(3), (std::vector<std::size_t>{2, 4, 0}));  // equal confidence: set order
    EXPECT_EQ(indices(10), (std::vector<std::size_t>{2, 4, 0, 3}));
    EXPECT_TRUE(indices(0).empty());
}

TEST(Inspect, AsciiDigit) {
    std::vector<std::uint8_t> pixels(kMnistPixels);
    pixels[1] = 255;
    pixels[kMnistSide] = 128;
    const std::string text = ascii_digit(pixels);
    EXPECT_EQ(text.size(), kMnistSide * (2 * kMnistSide + 1));
    EXPECT_EQ(text.substr(0, 6), "  @@  ");
    EXPECT_EQ(text.substr(2 * kMnistSide, 5), "\n++  ");
    pixels.pop_back();
    EXPECT_THROW((void)ascii_digit(pixels), std::invalid_argument);
}

TEST(Inspect, WeightTilesLayoutAndScale) {
    Tensor<float> weights({kMnistPixels, 17});  // 16 tiles, then one on a second row
    weights.at({1, 0}) = 0.5F;
    weights.at({2, 0}) = -0.5F;
    weights.at({3, 0}) = 0.25F;
    weights.at({5, 2}) = -3.0F;  // only negative: the scale must come from the magnitude
    weights.at({kMnistPixels - 1, 16}) = 8.0F;
    const GrayImage image = weight_tiles(weights);
    EXPECT_EQ(image.width, 16U * 29U - 1U);
    EXPECT_EQ(image.height, 2U * 29U - 1U);
    ASSERT_EQ(image.pixels.size(), image.width * image.height);
    EXPECT_EQ(image.pixels[0], 128);
    EXPECT_EQ(image.pixels[1], 255);
    EXPECT_EQ(image.pixels[2], 1);
    EXPECT_EQ(image.pixels[3], 192);  // 128 + 127/2, rounded
    EXPECT_EQ(image.pixels[28], 0);   // the line between two tiles
    EXPECT_EQ(image.pixels[29], 128);  // an all-zero neuron
    EXPECT_EQ(image.pixels[2 * 29 + 5], 1);
    EXPECT_EQ(image.pixels[(29 + 27) * image.width + 27], 255);

    EXPECT_THROW((void)weight_tiles(Tensor<float>({17, kMnistPixels})), std::invalid_argument);
    EXPECT_THROW((void)weight_tiles(Tensor<float>({kMnistPixels})), std::invalid_argument);
}

TEST(Inspect, Pgm) {
    EXPECT_EQ(encode_pgm({3, 1, {0, 65, 255}}), std::string("P5\n3 1\n255\n\0A\xFF", 14));
}

}  // namespace
