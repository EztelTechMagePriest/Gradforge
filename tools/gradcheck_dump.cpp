// Runs every tensor op on random inputs and prints inputs, output, seed and gradients for
// gradcheck.py to verify. Line format:
//   case <op> <f32|f64>
//   <role> <rank> <dims...> <values...>      role: in, target, out, seed, grad
// `grad` lines appear in the same order as `in` lines.

#include <cstddef>
#include <cstdio>
#include <functional>
#include <random>
#include <span>
#include <type_traits>
#include <vector>

#include "gradforge/ops.hpp"

namespace {

using gradforge::Shape;
using gradforge::Tensor;
using gradforge::Var;

template <typename T>
void print(const char* role, const Tensor<T>& t) {
    std::printf("%s %zu", role, t.rank());
    for (const std::size_t d : t.shape()) {
        std::printf(" %zu", d);
    }
    for (const T v : t.data()) {
        std::printf(" %.17g", static_cast<double>(v));  // 17 digits round-trip a double exactly
    }
    std::printf("\n");
}

template <typename T>
Tensor<T> random_tensor(Shape shape, std::mt19937_64& rng) {
    std::uniform_real_distribution<T> dist(-2, 2);
    Tensor<T> t(std::move(shape));
    for (T& v : t.data()) {
        v = dist(rng);
    }
    return t;
}

template <typename T>
using Op = std::function<Var<T>(const std::vector<Var<T>>&)>;

template <typename T>
void run(const char* name, const std::vector<Shape>& shapes, const Op<T>& op,
         std::mt19937_64& rng, std::span<const std::size_t> targets = {}) {
    std::printf("case %s %s\n", name, std::is_same_v<T, float> ? "f32" : "f64");
    std::vector<Var<T>> inputs;
    for (const Shape& shape : shapes) {
        inputs.emplace_back(random_tensor<T>(shape, rng), true);
        print("in", inputs.back().data());
    }
    if (!targets.empty()) {
        std::printf("target 1 %zu", targets.size());
        for (const std::size_t t : targets) {
            std::printf(" %zu", t);
        }
        std::printf("\n");
    }
    Var<T> out = op(inputs);
    print("out", out.data());
    // A random seed weights every output differently. With a plain sum, errors can cancel: the
    // gradient of sum(softmax) is zero whatever the Jacobian's details.
    const Tensor<T> seed = random_tensor<T>(out.data().shape(), rng);
    print("seed", seed);
    out.backward(seed);
    for (const Var<T>& input : inputs) {
        print("grad", input.grad());
    }
}

template <typename T>
void run_all() {
    std::mt19937_64 rng(2024);
    const std::vector<std::size_t> targets{2, 0, 1, 2, 2};
    using Vars = std::vector<Var<T>>;

    const Op<T> product = [](const Vars& v) { return matmul(v[0], v[1]); };
    const Op<T> add = [](const Vars& v) { return v[0] + v[1]; };
    run<T>("matmul", {{3, 4}, {4, 2}}, product, rng);
    run<T>("matmul", {{2, 67}, {67, 5}}, product, rng);  // crosses a tile edge and the unroll tail
    run<T>("add", {{3, 4}, {3, 4}}, add, rng);
    run<T>("add", {{3, 4}, {4}}, add, rng);  // bias
    run<T>("add", {{3, 1}, {1, 4}}, add, rng);
    run<T>("add", {{2, 1, 3}, {4, 1}}, add, rng);
    run<T>("add", {{3, 4}, {}}, add, rng);
    run<T>("relu", {{4, 5}}, [](const Vars& v) { return relu(v[0]); }, rng);
    run<T>("log_softmax", {{5, 3}}, [](const Vars& v) { return log_softmax(v[0]); }, rng);
    run<T>("nll", {{5, 3}}, [&](const Vars& v) { return nll(v[0], targets); }, rng, targets);
    run<T>("mean", {{3, 4}}, [](const Vars& v) { return mean(v[0]); }, rng);
    run<T>("mlp", {{5, 4}, {4, 6}, {6}, {6, 3}, {3}},
           [&](const Vars& v) {
               const Var<T> hidden = relu(matmul(v[0], v[1]) + v[2]);
               return mean(nll(log_softmax(matmul(hidden, v[3]) + v[4]), targets));
           },
           rng, targets);
}

}  // namespace

int main() {
    run_all<double>();
    run_all<float>();
}
