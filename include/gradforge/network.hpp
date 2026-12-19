#pragma once

#include <cstddef>
#include <random>
#include <span>
#include <vector>

#include "gradforge/ops.hpp"

namespace gradforge {

// Fully connected ReLU classifier on the tensor engine. The output layer is linear: it produces
// logits for log_softmax. (MLP in nn.hpp is the scalar engine's counterpart.)
class Network {
public:
    // `sizes` runs from input to output, e.g. {784, 128, 64, 10}. He initialisation, zero biases.
    Network(std::span<const std::size_t> sizes, std::mt19937_64& rng);

    // (batch, sizes.front()) -> (batch, sizes.back())
    [[nodiscard]] Var<float> operator()(const Var<float>& x) const;

    // Weight, bias, weight, bias, ... from input to output. The handles alias the network's own
    // tensors, so updating them trains the network.
    [[nodiscard]] const std::vector<Var<float>>& parameters() const { return parameters_; }

private:
    std::vector<Var<float>> parameters_;
};

}  // namespace gradforge
