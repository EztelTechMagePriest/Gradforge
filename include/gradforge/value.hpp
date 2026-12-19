#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>

namespace gradforge {

enum class Op : std::uint8_t { Leaf, Add, Sub, Mul, Div, Pow, Exp, Log, Tanh, Relu };

// One vertex of the computational graph. Edges point from an output to the inputs it was
// computed from, so ownership follows the edges and can never form a cycle.
struct Node {
    Node(double value, Op tag) : data(value), op(tag) {}
    ~Node();
    // Backward closures hold this node's address, so it must never be copied or moved.
    Node(const Node&) = delete;
    Node& operator=(const Node&) = delete;

    double data;
    double grad = 0.0;
    std::array<std::shared_ptr<Node>, 2> children;
    Op op;
    std::function<void()> backward;
};

// Handle to a Node. Copying aliases the node, as Python references do in micrograd.
// Not thread-safe: graph construction, backward() and destruction belong on one thread.
class Value {
public:
    // Implicit on purpose: this is what makes `2.0 * x` and `x + 1.0` work.
    Value(double data) : node_(std::make_shared<Node>(data, Op::Leaf)) {}

    // Declaring only the copies suppresses moves, so no moved-from Value with a null node exists.
    Value(const Value&) = default;
    Value& operator=(const Value&) = default;
    ~Value() = default;

    [[nodiscard]] double data() const { return node_->data; }
    [[nodiscard]] double grad() const { return node_->grad; }
    [[nodiscard]] Op op() const { return node_->op; }

    // For optimisers. A graph already built from this node caches results of the old value, so
    // rebuild the graph before calling backward() again.
    void set_data(double data) { node_->data = data; }
    void zero_grad() { node_->grad = 0.0; }

    // Seeds d(this)/d(this) = 1 and accumulates into every leaf below. Leaf gradients persist
    // across calls until zero_grad(); interior gradients are recomputed each time.
    void backward();

    friend Value operator+(const Value& a, const Value& b);
    friend Value operator-(const Value& a, const Value& b);
    friend Value operator*(const Value& a, const Value& b);
    friend Value operator/(const Value& a, const Value& b);
    friend Value pow(const Value& base, double exponent);
    friend Value exp(const Value& x);
    friend Value log(const Value& x);
    friend Value tanh(const Value& x);
    friend Value relu(const Value& x);

private:
    explicit Value(std::shared_ptr<Node> node) : node_(std::move(node)) {}

    template <typename Rule>
    static Value make(double data, Op op, std::shared_ptr<Node> a, std::shared_ptr<Node> b,
                      Rule rule);

    std::shared_ptr<Node> node_;
};

[[nodiscard]] Value operator+(const Value& a, const Value& b);
[[nodiscard]] Value operator-(const Value& a, const Value& b);
[[nodiscard]] Value operator*(const Value& a, const Value& b);
[[nodiscard]] Value operator/(const Value& a, const Value& b);
[[nodiscard]] Value pow(const Value& base, double exponent);
[[nodiscard]] Value exp(const Value& x);
[[nodiscard]] Value log(const Value& x);  // IEEE semantics: log(0) = -inf, log(<0) = NaN
[[nodiscard]] Value tanh(const Value& x);
[[nodiscard]] Value relu(const Value& x);
[[nodiscard]] inline Value operator-(const Value& x) { return -1.0 * x; }

}  // namespace gradforge
