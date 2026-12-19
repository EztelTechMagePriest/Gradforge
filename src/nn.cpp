#include "gradforge/nn.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>

namespace gradforge {

Neuron::Neuron(std::size_t inputs, Activation activation, std::mt19937_64& rng)
    : activation_(activation) {
    if (inputs == 0) {
        throw std::invalid_argument("Neuron: needs at least one input");
    }
    // A sum of n independent terms has n times the variance of one, so weights shrink by sqrt(n)
    // to keep signal magnitude stable across layers. ReLU zeroes half of its input, hence the
    // factor 2 (He); the others use 1 (LeCun).
    const double gain = activation == Activation::Relu ? 2.0 : 1.0;
    std::normal_distribution<double> dist(0.0, std::sqrt(gain / static_cast<double>(inputs)));
    weights_.reserve(inputs);
    // Random rather than constant: identical neurons would get identical gradients forever.
    std::generate_n(std::back_inserter(weights_), inputs, [&] { return Value(dist(rng)); });
}

Value Neuron::operator()(std::span<const Value> x) const {
    if (x.size() != weights_.size()) {
        throw std::invalid_argument("Neuron: input size does not match weight count");
    }
    Value sum = bias_;
    for (std::size_t i = 0; i < x.size(); ++i) {
        sum = sum + weights_[i] * x[i];
    }
    switch (activation_) {
        case Activation::Tanh: return tanh(sum);
        case Activation::Relu: return relu(sum);
        case Activation::Linear: break;
    }
    return sum;
}

void Neuron::append_parameters(std::vector<Value>& out) const {
    out.insert(out.end(), weights_.begin(), weights_.end());
    out.push_back(bias_);
}

Layer::Layer(std::size_t inputs, std::size_t outputs, Activation activation,
             std::mt19937_64& rng) {
    if (outputs == 0) {
        throw std::invalid_argument("Layer: needs at least one neuron");
    }
    neurons_.reserve(outputs);
    for (std::size_t i = 0; i < outputs; ++i) {
        neurons_.emplace_back(inputs, activation, rng);
    }
}

std::vector<Value> Layer::operator()(std::span<const Value> x) const {
    std::vector<Value> out;
    out.reserve(neurons_.size());
    for (const Neuron& neuron : neurons_) {
        out.push_back(neuron(x));
    }
    return out;
}

void Layer::append_parameters(std::vector<Value>& out) const {
    for (const Neuron& neuron : neurons_) {
        neuron.append_parameters(out);
    }
}

MLP::MLP(std::span<const std::size_t> sizes, Activation hidden, std::mt19937_64& rng) {
    if (sizes.size() < 2) {
        throw std::invalid_argument("MLP: needs an input and an output size");
    }
    layers_.reserve(sizes.size() - 1);
    for (std::size_t i = 0; i + 1 < sizes.size(); ++i) {
        const bool is_output = i + 2 == sizes.size();
        layers_.emplace_back(sizes[i], sizes[i + 1], is_output ? Activation::Linear : hidden, rng);
    }
}

std::vector<Value> MLP::operator()(std::span<const Value> x) const {
    std::vector<Value> activations(x.begin(), x.end());
    for (const Layer& layer : layers_) {
        activations = layer(activations);
    }
    return activations;
}

std::vector<Value> MLP::parameters() const {
    std::vector<Value> out;
    for (const Layer& layer : layers_) {
        layer.append_parameters(out);
    }
    return out;
}

void zero_grad(std::span<Value> parameters) {
    std::ranges::for_each(parameters, &Value::zero_grad);
}

void sgd_step(std::span<Value> parameters, double learning_rate) {
    for (Value& p : parameters) {
        p.set_data(p.data() - learning_rate * p.grad());
    }
}

}  // namespace gradforge
