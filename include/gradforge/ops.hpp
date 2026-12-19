#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <utility>

#include "gradforge/graph.hpp"
#include "gradforge/tensor.hpp"

namespace gradforge {

// Tensor counterpart of Node; the same ownership rules apply (see value.hpp).
template <std::floating_point T>
struct VarNode {
    VarNode(Tensor<T> value, bool needs_grad)
        : data(std::move(value)), grad(Shape{0}), requires_grad(needs_grad) {}
    ~VarNode() { detail::release_children(*this); }
    VarNode(const VarNode&) = delete;
    VarNode& operator=(const VarNode&) = delete;

    Tensor<T> data;
    // Shape {0} until first needed, so evaluation-only graphs do not pay for gradients.
    Tensor<T> grad;
    std::array<std::shared_ptr<VarNode>, 2> children;
    std::function<void()> backward;  // set only on op results that require a gradient
    bool requires_grad;
};

// Handle to a tensor in the computational graph. Copying aliases the node. Not thread-safe.
template <std::floating_point T>
class Var {
public:
    // Parameters pass requires_grad = true. Inputs leave it false, which skips computing
    // gradients nobody reads: for the first layer that is a whole extra matmul.
    explicit Var(Tensor<T> data, bool requires_grad = false);
    explicit Var(std::shared_ptr<VarNode<T>> node) : node_(std::move(node)) {}

    // Declaring only the copies suppresses moves, so no Var with a null node exists.
    Var(const Var&) = default;
    Var& operator=(const Var&) = default;
    ~Var() = default;

    [[nodiscard]] const Tensor<T>& data() const { return node_->data; }
    // Zeros for a leaf before backward(); shape {0} if no gradient has been computed.
    [[nodiscard]] const Tensor<T>& grad() const { return node_->grad; }
    [[nodiscard]] bool requires_grad() const { return node_->requires_grad; }
    // For writing ops.
    [[nodiscard]] const std::shared_ptr<VarNode<T>>& node() const { return node_; }

    // For optimisers. Rebuild the graph before calling backward() again.
    [[nodiscard]] std::span<T> mutable_data() { return node_->data.data(); }
    void zero_grad();

    // Accumulates d(this)/d(leaf) into every leaf that requires a gradient. Both overloads throw
    // std::logic_error if nothing in the graph does. This one needs a single-element result.
    void backward();
    // Vector-Jacobian product: as if backward() were called on sum(seed * this). Throws
    // std::invalid_argument if the shapes differ.
    void backward(const Tensor<T>& seed);

private:
    std::shared_ptr<VarNode<T>> node_;
};

// All ops throw std::invalid_argument on shapes they cannot handle.

// (m, n) x (n, p) -> (m, p)
template <std::floating_point T>
[[nodiscard]] Var<T> matmul(const Var<T>& a, const Var<T>& b);

// Elementwise sum with NumPy broadcasting, e.g. (batch, features) + (features).
template <std::floating_point T>
[[nodiscard]] Var<T> operator+(const Var<T>& a, const Var<T>& b);

template <std::floating_point T>
[[nodiscard]] Var<T> relu(const Var<T>& x);

// Log-probabilities over each row of a (batch, classes) tensor.
template <std::floating_point T>
[[nodiscard]] Var<T> log_softmax(const Var<T>& logits);

// Negative log-likelihood of each row's target class: (batch, classes) -> (batch).
// Throws std::out_of_range if a target is not a valid class.
template <std::floating_point T>
[[nodiscard]] Var<T> nll(const Var<T>& log_probs, std::span<const std::size_t> targets);

// Mean over all elements -> scalar.
template <std::floating_point T>
[[nodiscard]] Var<T> mean(const Var<T>& x);

extern template class Var<float>;
extern template class Var<double>;

}  // namespace gradforge
