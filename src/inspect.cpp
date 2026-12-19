#include "gradforge/inspect.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace gradforge {

Result<std::vector<Prediction>> predict(const Network& net, const MnistSet& set) {
    // Batched only to bound memory; the result does not depend on it.
    constexpr std::size_t kBatch = 256;
    std::vector<Prediction> predictions;
    predictions.reserve(set.size());
    for (std::size_t begin = 0; begin < set.size(); begin += kBatch) {
        std::vector<std::size_t> indices(std::min(kBatch, set.size() - begin));
        std::iota(indices.begin(), indices.end(), begin);
        const Var<float> log_probs = log_softmax(net(Var<float>(image_batch(set, indices))));
        const std::size_t classes = log_probs.data().shape()[1];
        for (std::size_t row = 0; row < indices.size(); ++row) {
            const auto r = log_probs.data().data().subspan(row * classes, classes);
            const auto best = std::ranges::max_element(r);
            // An infinite or NaN logit turns its whole row into NaN, so one check covers the row.
            if (!std::isfinite(*best)) {
                return Error{"the network's output is not finite"};
            }
            const std::size_t index = indices[row];
            predictions.push_back(
                {index, set.labels[index], static_cast<std::size_t>(best - r.begin()), *best});
        }
    }
    return predictions;
}

ConfusionMatrix confusion_matrix(std::span<const Prediction> predictions) {
    ConfusionMatrix counts{};
    for (const Prediction& p : predictions) {
        ++counts.at(p.truth).at(p.predicted);
    }
    return counts;
}

std::vector<Prediction> most_confident_errors(std::span<const Prediction> predictions,
                                              std::size_t count) {
    std::vector<Prediction> errors;
    std::ranges::copy_if(predictions, std::back_inserter(errors),
                         [](const Prediction& p) { return p.truth != p.predicted; });
    // Stable, because confidences that round to the same float would otherwise come in any order.
    std::ranges::stable_sort(errors, std::ranges::greater{}, &Prediction::log_confidence);
    errors.erase(errors.begin() + static_cast<std::ptrdiff_t>(std::min(count, errors.size())),
                 errors.end());
    return errors;
}

std::string ascii_digit(std::span<const std::uint8_t> pixels) {
    if (pixels.size() != kMnistPixels) {
        throw std::invalid_argument("ascii_digit: expected 28x28 pixels");
    }
    constexpr std::string_view kRamp = " .:-=+*#%@";
    std::string text;
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        // Terminal cells are about twice as tall as wide, so each pixel takes two.
        text.append(2, kRamp[pixels[i] * kRamp.size() / 256]);
        if ((i + 1) % kMnistSide == 0) {
            text += '\n';
        }
    }
    return text;
}

GrayImage weight_tiles(const Tensor<float>& weights) {
    if (weights.rank() != 2 || weights.shape()[0] != kMnistPixels || weights.shape()[1] == 0) {
        throw std::invalid_argument("weight_tiles: expected a (784, neurons) matrix");
    }
    constexpr std::size_t kColumns = 16;
    constexpr std::size_t kPitch = kMnistSide + 1;
    const std::size_t neurons = weights.shape()[1];
    const std::size_t columns = std::min(kColumns, neurons);
    const std::size_t rows = (neurons + columns - 1) / columns;
    GrayImage image{columns * kPitch - 1, rows * kPitch - 1, {}};
    image.pixels.resize(image.width * image.height);

    const auto w = weights.data();
    for (std::size_t n = 0; n < neurons; ++n) {
        // Scaled per neuron, or one strong neuron would wash out the rest. Symmetric about zero,
        // so that the same grey means "ignores this pixel" in every tile.
        float largest = 0.0F;
        for (std::size_t p = 0; p < kMnistPixels; ++p) {
            largest = std::max(largest, std::abs(w[p * neurons + n]));
        }
        const std::size_t top = n / columns * kPitch;
        const std::size_t left = n % columns * kPitch;
        for (std::size_t p = 0; p < kMnistPixels; ++p) {
            const float scaled = largest > 0.0F ? w[p * neurons + n] / largest : 0.0F;
            image.pixels[(top + p / kMnistSide) * image.width + left + p % kMnistSide] =
                static_cast<std::uint8_t>(std::lround(128.0F + 127.0F * scaled));
        }
    }
    return image;
}

std::string encode_pgm(const GrayImage& image) {
    std::string out =
        "P5\n" + std::to_string(image.width) + ' ' + std::to_string(image.height) + "\n255\n";
    out.append(image.pixels.begin(), image.pixels.end());
    return out;
}

}  // namespace gradforge
