#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "gradforge/value.hpp"

namespace gradforge {

enum class Activation : std::uint8_t { Linear, Tanh, Relu };

class Neuron {
public:
    Neuron(std::size_t inputs, Activation activation, std::mt19937_64& rng);
    [[nodiscard]] Value operator()(std::span<const Value> x) const;
    void append_parameters(std::vector<Value>& out) const;

private:
    std::vector<Value> weights_;
    Value bias_{0.0};
    Activation activation_;
};

class Layer {
public:
    Layer(std::size_t inputs, std::size_t outputs, Activation activation, std::mt19937_64& rng);
    [[nodiscard]] std::vector<Value> operator()(std::span<const Value> x) const;
    void append_parameters(std::vector<Value>& out) const;

private:
    std::vector<Neuron> neurons_;
};

// Fully connected network. `sizes` runs from input to output, e.g. {2, 16, 16, 1}. Hidden layers
// use `hidden`; the output layer is linear so the loss decides how to interpret it.
class MLP {
public:
    MLP(std::span<const std::size_t> sizes, Activation hidden, std::mt19937_64& rng);
    [[nodiscard]] std::vector<Value> operator()(std::span<const Value> x) const;
    // Handles alias the network's own nodes, so updating them trains the network.
    [[nodiscard]] std::vector<Value> parameters() const;

private:
    std::vector<Layer> layers_;
};

void zero_grad(std::span<Value> parameters);
void sgd_step(std::span<Value> parameters, double learning_rate);

}  // namespace gradforge
