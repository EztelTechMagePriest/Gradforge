#include "gradforge/value.hpp"

#include <algorithm>
#include <cmath>
#include <ranges>
#include <utility>
#include <vector>

#include "gradforge/graph.hpp"

namespace gradforge {

Node::~Node() { detail::release_children(*this); }

void Value::backward() {
    const std::vector<Node*> order = detail::topological_order(node_.get());
    for (Node* node : order) {
        // Keeping interior gradients from a previous call would propagate them a second time.
        if (node->op != Op::Leaf) {
            node->grad = 0.0;
        }
    }
    node_->grad += 1.0;
    for (Node* node : order | std::views::reverse) {
        if (node->backward) {
            node->backward();
        }
    }
}

// `rule` maps the finished output gradient to the inputs. The closure captures a raw pointer to
// its own node: a shared_ptr would be a self-cycle and leak. It cannot dangle, because the node
// owns the closure, and the inputs are kept alive by the node's children.
template <typename Rule>
Value Value::make(double data, Op op, std::shared_ptr<Node> a, std::shared_ptr<Node> b,
                  Rule rule) {
    auto node = std::make_shared<Node>(data, op);
    node->children = {std::move(a), std::move(b)};
    node->backward = [self = node.get(), rule] { rule(*self); };
    return Value(std::move(node));
}

// Every rule uses += because an input may feed several consumers (or both sides of one op, as in
// x * x), and the multivariate chain rule sums over all paths.

Value operator+(const Value& a, const Value& b) {
    return Value::make(a.data() + b.data(), Op::Add, a.node_, b.node_, [](Node& out) {
        out.children[0]->grad += out.grad;
        out.children[1]->grad += out.grad;
    });
}

Value operator-(const Value& a, const Value& b) {
    return Value::make(a.data() - b.data(), Op::Sub, a.node_, b.node_, [](Node& out) {
        out.children[0]->grad += out.grad;
        out.children[1]->grad -= out.grad;
    });
}

Value operator*(const Value& a, const Value& b) {
    return Value::make(a.data() * b.data(), Op::Mul, a.node_, b.node_, [](Node& out) {
        Node& lhs = *out.children[0];
        Node& rhs = *out.children[1];
        lhs.grad += rhs.data * out.grad;
        rhs.grad += lhs.data * out.grad;
    });
}

Value operator/(const Value& a, const Value& b) {
    return Value::make(a.data() / b.data(), Op::Div, a.node_, b.node_, [](Node& out) {
        Node& num = *out.children[0];
        Node& den = *out.children[1];
        num.grad += out.grad / den.data;
        // d(a/b)/db = -a/b^2 = -(a/b)/b, which reuses the forward result.
        den.grad -= out.grad * out.data / den.data;
    });
}

Value pow(const Value& base, double exponent) {
    return Value::make(std::pow(base.data(), exponent), Op::Pow, base.node_, nullptr,
                       [exponent](Node& out) {
                           // x^0 is constant; without this, x = 0 would give 0 * inf = NaN.
                           if (exponent == 0.0) {
                               return;
                           }
                           Node& x = *out.children[0];
                           x.grad += exponent * std::pow(x.data, exponent - 1.0) * out.grad;
                       });
}

Value exp(const Value& x) {
    return Value::make(std::exp(x.data()), Op::Exp, x.node_, nullptr,
                       [](Node& out) { out.children[0]->grad += out.data * out.grad; });
}

Value log(const Value& x) {
    return Value::make(std::log(x.data()), Op::Log, x.node_, nullptr, [](Node& out) {
        out.children[0]->grad += out.grad / out.children[0]->data;
    });
}

Value tanh(const Value& x) {
    return Value::make(std::tanh(x.data()), Op::Tanh, x.node_, nullptr, [](Node& out) {
        out.children[0]->grad += (1.0 - out.data * out.data) * out.grad;
    });
}

Value relu(const Value& x) {
    return Value::make(std::max(x.data(), 0.0), Op::Relu, x.node_, nullptr, [](Node& out) {
        // The kink has no derivative; 0 is a valid subgradient and the usual convention.
        if (out.children[0]->data > 0.0) {
            out.children[0]->grad += out.grad;
        }
    });
}

}  // namespace gradforge
