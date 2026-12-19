#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "gradforge/mnist.hpp"
#include "gradforge/network.hpp"
#include "gradforge/result.hpp"
#include "gradforge/tensor.hpp"

// Looking inside a trained MNIST classifier.
namespace gradforge {

struct Prediction {
    std::size_t index;  // into the MnistSet
    std::size_t truth;
    std::size_t predicted;
    float log_confidence;  // log-probability of `predicted`, always finite
};

// One prediction per image, in order. Fails if the network overflows: finite but absurd weights
// from a file can still produce NaN.
Result<std::vector<Prediction>> predict(const Network& net, const MnistSet& set);

// counts[truth][predicted]
using ConfusionMatrix = std::array<std::array<std::size_t, kMnistClasses>, kMnistClasses>;
[[nodiscard]] ConfusionMatrix confusion_matrix(std::span<const Prediction> predictions);

// The `count` wrong predictions with the highest confidence, or all of them if there are fewer.
[[nodiscard]] std::vector<Prediction> most_confident_errors(std::span<const Prediction> predictions,
                                                            std::size_t count);

// kMnistSide lines of text. Throws std::invalid_argument unless given kMnistPixels pixels.
[[nodiscard]] std::string ascii_digit(std::span<const std::uint8_t> pixels);

struct GrayImage {
    std::size_t width;
    std::size_t height;
    std::vector<std::uint8_t> pixels;
};

// One 28x28 tile per neuron of a (kMnistPixels, neurons) weight matrix, 16 tiles to a row with
// black lines between them. Mid-grey is zero, lighter is positive. Throws std::invalid_argument on
// any other shape. The weights must be finite.
[[nodiscard]] GrayImage weight_tiles(const Tensor<float>& weights);

// Binary PGM (P5).
[[nodiscard]] std::string encode_pgm(const GrayImage& image);

}  // namespace gradforge
