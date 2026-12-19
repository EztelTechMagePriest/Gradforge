// Trains the scalar engine on two interleaved half-circles and prints the loss curve.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "gradforge/nn.hpp"

namespace {

using gradforge::Activation;
using gradforge::MLP;
using gradforge::Value;

struct Sample {
    double x;
    double y;
    double label;  // -1 or +1
};

std::vector<Sample> make_moons(std::size_t count, double noise, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> angle(0.0, std::numbers::pi);
    std::normal_distribution<double> jitter(0.0, noise);
    std::vector<Sample> samples;
    samples.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const double t = angle(rng);
        const bool upper = i % 2 == 0;
        const double x = upper ? std::cos(t) : 1.0 - std::cos(t);
        const double y = upper ? std::sin(t) : 0.5 - std::sin(t);
        samples.push_back({x + jitter(rng), y + jitter(rng), upper ? 1.0 : -1.0});
    }
    return samples;
}

Value score(const MLP& net, const Sample& s) {
    const std::array<Value, 2> input{s.x, s.y};
    return net(input).front();
}

double accuracy(const MLP& net, const std::vector<Sample>& samples) {
    const auto correct = std::ranges::count_if(
        samples, [&](const Sample& s) { return score(net, s).data() * s.label > 0.0; });
    return static_cast<double>(correct) / static_cast<double>(samples.size());
}

}  // namespace

int main() {
    constexpr int epochs = 200;
    constexpr double learning_rate = 0.2;
    std::mt19937_64 rng(1337);
    const std::vector<Sample> train = make_moons(100, 0.1, rng);
    const std::vector<Sample> test = make_moons(200, 0.1, rng);

    const std::array<std::size_t, 4> sizes{2, 16, 16, 1};
    const MLP net(sizes, Activation::Relu, rng);
    std::vector<Value> parameters = net.parameters();
    std::printf("two moons: %zu train, %zu test, %zu parameters\n\n", train.size(), test.size(),
                parameters.size());
    std::printf("epoch    loss  train acc\n");

    for (int epoch = 0; epoch <= epochs; ++epoch) {
        // Hinge loss: zero once a sample is on the right side by a margin of 1, so training
        // effort goes to points near the boundary.
        Value loss(0.0);
        for (const Sample& s : train) {
            loss = loss + relu(1.0 - s.label * score(net, s));
        }
        loss = loss / static_cast<double>(train.size());

        if (epoch % 10 == 0) {
            const std::string bar(static_cast<std::size_t>(std::clamp(loss.data(), 0.0, 1.5) * 40),
                                  '#');
            std::printf("%5d  %.4f     %5.1f%%  %s\n", epoch, loss.data(),
                        100.0 * accuracy(net, train), bar.c_str());
        }
        gradforge::zero_grad(parameters);
        loss.backward();
        gradforge::sgd_step(parameters, learning_rate);
    }
    std::printf("\ntest accuracy: %.1f%%\n", 100.0 * accuracy(net, test));
}
