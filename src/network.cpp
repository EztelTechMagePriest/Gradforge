#include "gradforge/network.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace gradforge {

Network::Network(std::span<const std::size_t> sizes, std::mt19937_64& rng) {
    if (sizes.size() < 2 || std::ranges::find(sizes, std::size_t{0}) != sizes.end()) {
        throw std::invalid_argument("Network: needs at least two non-zero layer sizes");
    }
    for (std::size_t i = 0; i + 1 < sizes.size(); ++i) {
        // He: ReLU zeroes half the signal, so a variance of 2/n rather than 1/n keeps its
        // magnitude stable from layer to layer.
        std::normal_distribution<float> he(0.0F, std::sqrt(2.0F / static_cast<float>(sizes[i])));
        Tensor<float> weight({sizes[i], sizes[i + 1]});
        std::ranges::generate(weight.data(), [&] { return he(rng); });
        parameters_.emplace_back(std::move(weight), true);
        // Random weights already make the neurons differ, so biases can start at zero.
        parameters_.emplace_back(Tensor<float>({sizes[i + 1]}), true);
    }
}

Var<float> Network::operator()(const Var<float>& x) const {
    Var<float> h = x;
    for (std::size_t i = 0; i < parameters_.size(); i += 2) {
        h = matmul(h, parameters_[i]) + parameters_[i + 1];
        if (i + 2 < parameters_.size()) {
            h = relu(h);
        }
    }
    return h;
}

}  // namespace gradforge
