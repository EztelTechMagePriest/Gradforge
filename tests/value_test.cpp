#include "gradforge/value.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

using gradforge::Op;
using gradforge::Value;

using Inputs = std::vector<Value>;

struct GradCase {
    std::string name;
    std::function<Value(const Inputs&)> f;
    std::vector<std::vector<double>> points;
};

Inputs make_inputs(const std::vector<double>& x) { return {x.begin(), x.end()}; }

class GradCheck : public testing::TestWithParam<GradCase> {};

// Central differences: the error is O(eps^2) instead of O(eps), and eps = 1e-5 is close to where
// truncation error and floating-point cancellation balance for doubles.
TEST_P(GradCheck, MatchesCentralDifferences) {
    constexpr double eps = 1e-5;
    constexpr double tolerance = 1e-7;
    const GradCase& c = GetParam();
    double worst = 0.0;

    for (const auto& point : c.points) {
        Inputs inputs = make_inputs(point);
        c.f(inputs).backward();

        for (std::size_t i = 0; i < point.size(); ++i) {
            auto up = point;
            auto down = point;
            up[i] += eps;
            down[i] -= eps;
            const double numeric =
                (c.f(make_inputs(up)).data() - c.f(make_inputs(down)).data()) / (2.0 * eps);
            const double analytic = inputs[i].grad();
            // The floor avoids 0/0 where both gradients vanish (e.g. relu below zero).
            const double scale = std::max({std::abs(numeric), std::abs(analytic), 1e-8});
            const double error = std::abs(numeric - analytic) / scale;
            worst = std::max(worst, error);
            EXPECT_LT(error, tolerance) << c.name << " input " << i << ": analytic " << analytic
                                        << ", numeric " << numeric;
        }
    }
    std::printf("    %-12s max relative error %.2e\n", c.name.c_str(), worst);
}

const std::vector<std::vector<double>> kPairs{{2.0, 3.0}, {-1.5, 0.7}, {0.3, -2.2}};
const std::vector<std::vector<double>> kAny{{-1.3}, {0.4}, {2.1}};
const std::vector<std::vector<double>> kPositive{{0.2}, {1.0}, {3.7}};

INSTANTIATE_TEST_SUITE_P(
    EveryOp, GradCheck,
    testing::Values(
        GradCase{"add", [](const Inputs& x) { return x[0] + x[1]; }, kPairs},
        GradCase{"sub", [](const Inputs& x) { return x[0] - x[1]; }, kPairs},
        GradCase{"mul", [](const Inputs& x) { return x[0] * x[1]; }, kPairs},
        GradCase{"div", [](const Inputs& x) { return x[0] / x[1]; }, kPairs},
        GradCase{"neg", [](const Inputs& x) { return -x[0]; }, kAny},
        GradCase{"pow_cube", [](const Inputs& x) { return pow(x[0], 3.0); }, kAny},
        GradCase{"pow_invsqrt", [](const Inputs& x) { return pow(x[0], -0.5); }, kPositive},
        GradCase{"exp", [](const Inputs& x) { return exp(x[0]); }, kAny},
        GradCase{"log", [](const Inputs& x) { return log(x[0]); }, kPositive},
        GradCase{"tanh", [](const Inputs& x) { return tanh(x[0]); }, kAny},
        GradCase{"relu", [](const Inputs& x) { return relu(x[0]); }, kAny},
        GradCase{"scalar_lhs", [](const Inputs& x) { return 2.0 / (3.0 - 4.0 * (1.0 + x[0])); }, kAny},
        GradCase{"scalar_rhs", [](const Inputs& x) { return ((x[0] + 1.0) * 4.0 - 3.0) / 2.0; }, kAny},
        GradCase{"composite",
                 [](const Inputs& x) {
                     const Value shared = x[0] * x[1] + x[0];
                     return tanh(shared) * exp(shared / 4.0) + log(shared * shared + 1.0);
                 },
                 kPairs}),
    [](const testing::TestParamInfo<GradCase>& test) { return test.param.name; });

TEST(Value, ForwardValuesAndOpTag) {
    const Value x(2.0);
    EXPECT_DOUBLE_EQ((x * 3.0 - 1.0).data(), 5.0);
    EXPECT_DOUBLE_EQ(relu(Value(-2.0)).data(), 0.0);
    EXPECT_EQ(x.op(), Op::Leaf);
    EXPECT_EQ((x * x).op(), Op::Mul);
}

TEST(Value, SameInputOnBothSidesSumsBothPaths) {
    const Value x(3.0);
    (x * x).backward();
    EXPECT_DOUBLE_EQ(x.grad(), 6.0);
}

// `a` reaches the output by two paths of different length. Any order that is not topological
// propagates a's gradient before the longer path has contributed.
TEST(Value, DiamondWaitsForEveryConsumer) {
    const Value x(2.0);
    const Value a = x * 3.0;
    (a + (a * 5.0) * 7.0).backward();
    EXPECT_DOUBLE_EQ(a.grad(), 36.0);
    EXPECT_DOUBLE_EQ(x.grad(), 108.0);
}

TEST(Value, RepeatedBackwardAccumulatesOnlyInLeaves) {
    Value x(2.0);
    const Value mid = x * x;
    Value y = mid * 3.0;
    y.backward();
    y.backward();
    EXPECT_DOUBLE_EQ(mid.grad(), 3.0);
    EXPECT_DOUBLE_EQ(x.grad(), 24.0);
    x.zero_grad();
    y.backward();
    EXPECT_DOUBLE_EQ(x.grad(), 12.0);
}

TEST(Value, ReluSubgradientAtKinkIsZero) {
    const Value x(0.0);
    relu(x).backward();
    EXPECT_DOUBLE_EQ(x.grad(), 0.0);
}

TEST(Value, PowZeroExponentHasZeroGradientAtZero) {
    const Value x(0.0);
    pow(x, 0.0).backward();
    EXPECT_DOUBLE_EQ(x.grad(), 0.0);
}

TEST(Value, GraphOutlivesInputHandles) {
    const Value x(2.0);
    Value y(0.0);
    {
        const Value temporary = x * 3.0;
        y = temporary * temporary;
    }
    y.backward();
    EXPECT_DOUBLE_EQ(x.grad(), 36.0);
}

// A recursive backward() or a recursive destructor would overflow the stack here.
TEST(Value, MillionNodeChainNeitherOverflowsForwardNorOnDestruction) {
    const Value x(1.0);
    {
        Value y = x;
        for (int i = 0; i < 1'000'000; ++i) {
            y = y + 1.0;
        }
        y.backward();
    }
    EXPECT_DOUBLE_EQ(x.grad(), 1.0);
}

}  // namespace
