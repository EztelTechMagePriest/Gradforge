#include "gradforge/optim.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <utility>

namespace gradforge {

void Optimizer::zero_grad() { std::ranges::for_each(parameters_, &Var<float>::zero_grad); }

std::vector<std::vector<float>> Optimizer::zeros_like_parameters() const {
    std::vector<std::vector<float>> buffers;
    buffers.reserve(parameters_.size());
    std::ranges::transform(parameters_, std::back_inserter(buffers), [](const Var<float>& p) {
        return std::vector<float>(p.data().size());
    });
    return buffers;
}

Sgd::Sgd(std::vector<Var<float>> parameters, float learning_rate, float momentum)
    : Optimizer(std::move(parameters)),
      learning_rate_(learning_rate),
      momentum_(momentum),
      velocity_(zeros_like_parameters()) {}

void Sgd::step() {
    for (std::size_t p = 0; p < parameters_.size(); ++p) {
        const auto grad = parameters_[p].grad().data();
        const auto data = parameters_[p].mutable_data();
        auto& velocity = velocity_[p];
        for (std::size_t i = 0; i < data.size(); ++i) {
            velocity[i] = momentum_ * velocity[i] + grad[i];
            data[i] -= learning_rate_ * velocity[i];
        }
    }
}

Adam::Adam(std::vector<Var<float>> parameters, float learning_rate)
    : Optimizer(std::move(parameters)),
      learning_rate_(learning_rate),
      mean_(zeros_like_parameters()),
      variance_(zeros_like_parameters()) {}

void Adam::step() {
    constexpr float beta1 = 0.9F;
    constexpr float beta2 = 0.999F;
    constexpr float epsilon = 1e-8F;
    beta1_power_ *= 0.9;
    beta2_power_ *= 0.999;
    // Both averages start at 0 and so begin too small, the second far more than the first.
    // Uncorrected, the first steps would be several times too large.
    const auto mean_scale = static_cast<float>(1.0 / (1.0 - beta1_power_));
    const auto variance_scale = static_cast<float>(1.0 / (1.0 - beta2_power_));
    for (std::size_t p = 0; p < parameters_.size(); ++p) {
        const auto grad = parameters_[p].grad().data();
        const auto data = parameters_[p].mutable_data();
        auto& mean = mean_[p];
        auto& variance = variance_[p];
        for (std::size_t i = 0; i < data.size(); ++i) {
            mean[i] = beta1 * mean[i] + (1.0F - beta1) * grad[i];
            variance[i] = beta2 * variance[i] + (1.0F - beta2) * grad[i] * grad[i];
            data[i] -= learning_rate_ * (mean[i] * mean_scale) /
                       (std::sqrt(variance[i] * variance_scale) + epsilon);
        }
    }
}

}  // namespace gradforge
