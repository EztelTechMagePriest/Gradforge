#include "gradforge/ops.hpp"

#include <algorithm>
#include <cmath>
#include <ranges>
#include <stdexcept>
#include <vector>

#include "gradforge/matmul.hpp"

namespace gradforge {

namespace {

template <typename T>
using NodePtr = std::shared_ptr<VarNode<T>>;

// `rule` reads the finished out.grad and accumulates into the children that require a gradient.
// Like the scalar engine, the closure holds a raw pointer to its own node to avoid a cycle.
template <typename T, typename Rule>
Var<T> make_result(Tensor<T> data, NodePtr<T> a, NodePtr<T> b, Rule rule) {
    const bool needs_grad = a->requires_grad || (b && b->requires_grad);
    auto node = std::make_shared<VarNode<T>>(std::move(data), needs_grad);
    if (needs_grad) {
        // Without a gradient the inputs are not linked at all, so they can be freed early.
        node->children = {std::move(a), std::move(b)};
        node->backward = [self = node.get(), rule = std::move(rule)] { rule(*self); };
    }
    return Var<T>(std::move(node));
}

template <typename T>
Tensor<T> transposed(const Tensor<T>& x) {
    const std::size_t rows = x.shape()[0];
    const std::size_t cols = x.shape()[1];
    Tensor<T> out({cols, rows});
    const std::span<const T> in = x.data();
    const std::span<T> result = out.data();
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            result[j * rows + i] = in[i * cols + j];
        }
    }
    return out;
}

// NumPy rule: align shapes at the last dimension; sizes must match or be 1.
Shape broadcast_shape(const Shape& a, const Shape& b) {
    const std::size_t rank = std::max(a.size(), b.size());
    Shape out(rank);
    for (std::size_t back = 1; back <= rank; ++back) {
        const std::size_t da = back <= a.size() ? a[a.size() - back] : 1;
        const std::size_t db = back <= b.size() ? b[b.size() - back] : 1;
        if (da != db && da != 1 && db != 1) {
            throw std::invalid_argument("add: shapes cannot be broadcast together");
        }
        out[rank - back] = da == 1 ? db : da;
    }
    return out;
}

// Strides for reading `x` as if it had shape `out`. A repeated dimension gets stride 0, which
// revisits the same elements instead of materialising copies.
template <typename T>
std::vector<std::size_t> broadcast_strides(const Tensor<T>& x, const Shape& out) {
    std::vector<std::size_t> strides(out.size(), 0);
    const std::size_t offset = out.size() - x.rank();
    for (std::size_t d = 0; d < x.rank(); ++d) {
        strides[offset + d] = x.shape()[d] == 1 ? 0 : x.strides()[d];
    }
    return strides;
}

// Calls f(out_index, a_index, b_index) for every element of `out`, in row-major order.
template <typename T, typename F>
void for_each_broadcast(const Tensor<T>& out, const Tensor<T>& a, const Tensor<T>& b, F f) {
    const Shape& shape = out.shape();
    const auto step_a = broadcast_strides(a, shape);
    const auto step_b = broadcast_strides(b, shape);
    std::vector<std::size_t> index(shape.size(), 0);
    std::size_t ia = 0;
    std::size_t ib = 0;
    for (std::size_t o = 0; o < out.size(); ++o) {
        f(o, ia, ib);
        // Odometer: advance the last dimension, carrying into earlier ones.
        for (std::size_t d = shape.size(); d-- > 0;) {
            ia += step_a[d];
            ib += step_b[d];
            if (++index[d] < shape[d]) {
                break;
            }
            ia -= step_a[d] * shape[d];
            ib -= step_b[d] * shape[d];
            index[d] = 0;
        }
    }
}

}  // namespace

template <std::floating_point T>
Var<T>::Var(Tensor<T> data, bool requires_grad)
    : node_(std::make_shared<VarNode<T>>(std::move(data), requires_grad)) {
    if (requires_grad) {
        node_->grad = Tensor<T>(node_->data.shape());
    }
}

template <std::floating_point T>
void Var<T>::zero_grad() {
    std::ranges::fill(node_->grad.data(), T{0});
}

template <std::floating_point T>
void Var<T>::backward() {
    if (node_->data.size() != 1) {
        throw std::logic_error("backward: only a single-element result has an implicit seed");
    }
    backward(Tensor<T>(node_->data.shape(), {T{1}}));
}

template <std::floating_point T>
void Var<T>::backward(const Tensor<T>& seed) {
    if (!node_->requires_grad) {
        throw std::logic_error("backward: nothing in this graph requires a gradient");
    }
    if (seed.shape() != node_->data.shape()) {
        throw std::invalid_argument("backward: seed shape does not match");
    }
    const auto order = detail::topological_order(node_.get());
    for (VarNode<T>* node : order) {
        // Interior nodes start from zero on every call; leaves keep accumulating.
        if (node->backward) {
            node->grad = Tensor<T>(node->data.shape());
        }
    }
    const std::span<T> root_grad = node_->grad.data();
    std::ranges::transform(root_grad, seed.data(), root_grad.begin(), std::plus<>{});
    for (VarNode<T>* node : order | std::views::reverse) {
        if (node->backward) {
            node->backward();
        }
    }
}

template <std::floating_point T>
Var<T> matmul(const Var<T>& a, const Var<T>& b) {
    if (a.data().rank() != 2 || b.data().rank() != 2) {
        throw std::invalid_argument("matmul: both operands must be matrices");
    }
    Tensor<T> out({a.data().shape()[0], b.data().shape()[1]});
    matmul_blocked(a.data(), b.data(), out);
    return make_result<T>(std::move(out), a.node(), b.node(), [](VarNode<T>& c) {
        VarNode<T>& lhs = *c.children[0];
        VarNode<T>& rhs = *c.children[1];
        // Transposing costs O(n^2) and lets the O(n^3) part reuse the one fast kernel.
        if (lhs.requires_grad) {
            matmul_blocked(c.grad, transposed(rhs.data), lhs.grad);
        }
        if (rhs.requires_grad) {
            matmul_blocked(transposed(lhs.data), c.grad, rhs.grad);
        }
    });
}

template <std::floating_point T>
Var<T> operator+(const Var<T>& a, const Var<T>& b) {
    Tensor<T> out(broadcast_shape(a.data().shape(), b.data().shape()));
    const std::span<const T> in_a = a.data().data();
    const std::span<const T> in_b = b.data().data();
    const std::span<T> result = out.data();
    for_each_broadcast(out, a.data(), b.data(), [&](std::size_t o, std::size_t i, std::size_t j) {
        result[o] = in_a[i] + in_b[j];
    });
    return make_result<T>(std::move(out), a.node(), b.node(), [](VarNode<T>& c) {
        VarNode<T>& lhs = *c.children[0];
        VarNode<T>& rhs = *c.children[1];
        const std::span<const T> g = c.grad.data();
        const std::span<T> grad_a = lhs.grad.data();
        const std::span<T> grad_b = rhs.grad.data();
        // An element that was broadcast to many outputs receives the sum of their gradients.
        // Walking the same strides with += does that without a separate reduction step.
        for_each_broadcast(c.data, lhs.data, rhs.data,
                           [&](std::size_t o, std::size_t i, std::size_t j) {
                               if (lhs.requires_grad) {
                                   grad_a[i] += g[o];
                               }
                               if (rhs.requires_grad) {
                                   grad_b[j] += g[o];
                               }
                           });
    });
}

template <std::floating_point T>
Var<T> relu(const Var<T>& x) {
    Tensor<T> out(x.data().shape());
    std::ranges::transform(x.data().data(), out.data().begin(),
                           [](T v) { return std::max(v, T{0}); });
    return make_result<T>(std::move(out), x.node(), nullptr, [](VarNode<T>& c) {
        VarNode<T>& in = *c.children[0];
        const std::span<const T> value = in.data.data();
        const std::span<const T> g = c.grad.data();
        const std::span<T> grad = in.grad.data();
        for (std::size_t i = 0; i < g.size(); ++i) {
            grad[i] += value[i] > T{0} ? g[i] : T{0};
        }
    });
}

template <std::floating_point T>
Var<T> log_softmax(const Var<T>& logits) {
    const Shape& shape = logits.data().shape();
    if (shape.size() != 2 || shape[1] == 0) {
        throw std::invalid_argument("log_softmax: expected a (batch, classes) tensor");
    }
    const std::size_t classes = shape[1];
    Tensor<T> out(shape);
    for (std::size_t row = 0; row < shape[0]; ++row) {
        const auto x = logits.data().data().subspan(row * classes, classes);
        const auto y = out.data().subspan(row * classes, classes);
        // log(sum exp(x)) = m + log(sum exp(x - m)). With m = max(x) every exponent is <= 0, so
        // nothing overflows, and one term is exp(0) = 1, so the log never sees 0.
        const T m = std::ranges::max(x);
        T sum = 0;
        for (const T v : x) {
            sum += std::exp(v - m);
        }
        const T log_sum = std::log(sum);
        // (v - m) - log_sum, not v - (m + log_sum): the latter rounds log_sum away for large m.
        std::ranges::transform(x, y.begin(), [&](T v) { return (v - m) - log_sum; });
    }
    return make_result<T>(std::move(out), logits.node(), nullptr, [classes](VarNode<T>& c) {
        const std::span<const T> log_p = c.data.data();
        const std::span<const T> g = c.grad.data();
        const std::span<T> grad = c.children[0]->grad.data();
        for (std::size_t begin = 0; begin < g.size(); begin += classes) {
            T total = 0;
            for (const T v : g.subspan(begin, classes)) {
                total += v;
            }
            for (std::size_t j = begin; j < begin + classes; ++j) {
                grad[j] += g[j] - std::exp(log_p[j]) * total;
            }
        }
    });
}

template <std::floating_point T>
Var<T> nll(const Var<T>& log_probs, std::span<const std::size_t> targets) {
    const Shape& shape = log_probs.data().shape();
    if (shape.size() != 2 || shape[0] != targets.size()) {
        throw std::invalid_argument("nll: expected (batch, classes) and one target per row");
    }
    const std::size_t classes = shape[1];
    // Labels come from files, so a bad one must not become an out-of-bounds read.
    if (std::ranges::any_of(targets, [&](std::size_t t) { return t >= classes; })) {
        throw std::out_of_range("nll: target is not a valid class");
    }
    std::vector<std::size_t> picked(targets.size());
    for (std::size_t row = 0; row < targets.size(); ++row) {
        picked[row] = row * classes + targets[row];
    }
    Tensor<T> out({targets.size()});
    const std::span<const T> log_p = log_probs.data().data();
    std::ranges::transform(picked, out.data().begin(), [&](std::size_t i) { return -log_p[i]; });
    // The closure owns `picked`: the caller's span may be gone by the time backward() runs.
    return make_result<T>(std::move(out), log_probs.node(), nullptr,
                          [picked = std::move(picked)](VarNode<T>& c) {
                              const std::span<const T> g = c.grad.data();
                              const std::span<T> grad = c.children[0]->grad.data();
                              for (std::size_t row = 0; row < picked.size(); ++row) {
                                  grad[picked[row]] -= g[row];
                              }
                          });
}

template <std::floating_point T>
Var<T> mean(const Var<T>& x) {
    if (x.data().size() == 0) {
        throw std::invalid_argument("mean: empty tensor");
    }
    const T count = static_cast<T>(x.data().size());
    T sum = 0;
    for (const T v : x.data().data()) {
        sum += v;
    }
    return make_result<T>(Tensor<T>(Shape{}, {sum / count}), x.node(), nullptr,
                          [count](VarNode<T>& c) {
                              const T share = c.grad.data()[0] / count;
                              for (T& g : c.children[0]->grad.data()) {
                                  g += share;
                              }
                          });
}

#define GRADFORGE_INSTANTIATE(T)                                      \
    template class Var<T>;                                            \
    template Var<T> matmul(const Var<T>&, const Var<T>&);             \
    template Var<T> operator+(const Var<T>&, const Var<T>&);          \
    template Var<T> relu(const Var<T>&);                              \
    template Var<T> log_softmax(const Var<T>&);                       \
    template Var<T> nll(const Var<T>&, std::span<const std::size_t>); \
    template Var<T> mean(const Var<T>&);

GRADFORGE_INSTANTIATE(float)
GRADFORGE_INSTANTIATE(double)

}  // namespace gradforge
