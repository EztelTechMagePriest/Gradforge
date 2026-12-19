#pragma once

#include <utility>
#include <vector>

#include "gradforge/ops.hpp"

namespace gradforge {

class Optimizer {
public:
    explicit Optimizer(std::vector<Var<float>> parameters) : parameters_(std::move(parameters)) {}
    virtual ~Optimizer() = default;
    Optimizer(const Optimizer&) = delete;
    Optimizer& operator=(const Optimizer&) = delete;

    void zero_grad();
    virtual void step() = 0;

protected:
    // One zero-filled buffer per parameter, for running averages.
    [[nodiscard]] std::vector<std::vector<float>> zeros_like_parameters() const;

    std::vector<Var<float>> parameters_;
};

// v = momentum * v + g;  p -= lr * v
class Sgd final : public Optimizer {
public:
    Sgd(std::vector<Var<float>> parameters, float learning_rate, float momentum);
    void step() override;

private:
    float learning_rate_;
    float momentum_;
    std::vector<std::vector<float>> velocity_;
};

// Kingma & Ba, 2015, with their default hyperparameters.
class Adam final : public Optimizer {
public:
    explicit Adam(std::vector<Var<float>> parameters, float learning_rate = 1e-3F);
    void step() override;

private:
    float learning_rate_;
    // Running beta^t, used to correct the averages for starting at zero.
    double beta1_power_ = 1.0;
    double beta2_power_ = 1.0;
    std::vector<std::vector<float>> mean_;
    std::vector<std::vector<float>> variance_;
};

}  // namespace gradforge
