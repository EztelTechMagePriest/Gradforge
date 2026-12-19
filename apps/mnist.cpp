// Trains 784-128-64-10 on MNIST.
//   mnist <sgd|adam> [epochs]
// Reads data/, writes results/<optimizer>.csv and results/<optimizer>.gfw.

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gradforge/mnist.hpp"
#include "gradforge/network.hpp"
#include "gradforge/optim.hpp"
#include "gradforge/serialize.hpp"

namespace {

using namespace gradforge;

constexpr std::size_t kBatch = 64;

struct Metrics {
    double loss;
    double accuracy;
};

std::size_t count_correct(const Tensor<float>& scores, std::span<const std::size_t> labels) {
    const std::size_t classes = scores.shape()[1];
    std::size_t correct = 0;
    for (std::size_t row = 0; row < labels.size(); ++row) {
        const auto r = scores.data().subspan(row * classes, classes);
        const auto best = static_cast<std::size_t>(std::ranges::max_element(r) - r.begin());
        correct += best == labels[row] ? 1U : 0U;
    }
    return correct;
}

// One pass over `order`. Updates the network if an optimiser is given. Training metrics are
// therefore averages over the epoch, measured before each update.
Metrics run_epoch(const Network& net, const MnistSet& set, std::span<const std::size_t> order,
                  Optimizer* optimizer) {
    double loss_sum = 0.0;
    std::size_t correct = 0;
    for (std::size_t begin = 0; begin < order.size(); begin += kBatch) {
        const auto indices = order.subspan(begin, std::min(kBatch, order.size() - begin));
        const auto labels = label_batch(set, indices);
        const Var<float> log_probs = log_softmax(net(Var<float>(image_batch(set, indices))));
        Var<float> loss = mean(nll(log_probs, labels));
        if (optimizer != nullptr) {
            optimizer->zero_grad();
            loss.backward();
            optimizer->step();
        }
        // The last batch may be smaller, so weight by size.
        loss_sum += static_cast<double>(loss.data().at({})) * static_cast<double>(labels.size());
        correct += count_correct(log_probs.data(), labels);
    }
    const auto n = static_cast<double>(order.size());
    return {loss_sum / n, static_cast<double>(correct) / n};
}

int fail(const std::string& message) {
    std::fprintf(stderr, "error: %s\n", message.c_str());
    return EXIT_FAILURE;
}

}  // namespace

int main(int argc, char** argv) {
    const std::span<char*> args(argv, static_cast<std::size_t>(argc));
    const std::string name = args.size() > 1 ? args[1] : "";
    int epochs = 10;
    bool valid = (name == "sgd" || name == "adam") && args.size() <= 3;
    if (valid && args.size() == 3) {
        const std::string_view text = args[2];
        const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), epochs);
        valid = ec == std::errc{} && end == text.data() + text.size() && epochs > 0;
    }
    if (!valid) {
        return fail("usage: mnist <sgd|adam> [epochs]");
    }

    const auto train = load_mnist("data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte");
    if (!train) {
        return fail(train.error() + " (run tools/fetch_mnist.sh first)");
    }
    const auto test = load_mnist("data/t10k-images-idx3-ubyte", "data/t10k-labels-idx1-ubyte");
    if (!test) {
        return fail(test.error());
    }

    // Both optimisers start from the same weights and see the same batches.
    std::mt19937_64 rng(1234);
    const std::array<std::size_t, 4> sizes{kMnistPixels, 128, 64, kMnistClasses};
    const Network net(sizes, rng);
    std::unique_ptr<Optimizer> optimizer;
    if (name == "sgd") {
        optimizer = std::make_unique<Sgd>(net.parameters(), 0.05F, 0.9F);
    } else {
        optimizer = std::make_unique<Adam>(net.parameters(), 1e-3F);
    }

    std::error_code ec;
    std::filesystem::create_directories("results", ec);
    const std::string stem = "results/" + name;
    std::ofstream csv(stem + ".csv");
    csv << "epoch,train_loss,train_accuracy,test_loss,test_accuracy,seconds\n";
    if (!csv) {
        return fail("cannot write " + stem + ".csv");
    }

    std::vector<std::size_t> train_order(train.value().size());
    std::iota(train_order.begin(), train_order.end(), std::size_t{0});
    std::vector<std::size_t> test_order(test.value().size());
    std::iota(test_order.begin(), test_order.end(), std::size_t{0});

    std::printf("%s\nepoch  train loss  train acc  test loss  test acc  train s\n", name.c_str());
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        std::ranges::shuffle(train_order, rng);
        const auto start = std::chrono::steady_clock::now();
        const Metrics t = run_epoch(net, train.value(), train_order, optimizer.get());
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        const Metrics e = run_epoch(net, test.value(), test_order, nullptr);
        std::printf("%5d  %10.4f  %8.2f%%  %9.4f  %7.2f%%  %7.2f\n", epoch, t.loss,
                    100.0 * t.accuracy, e.loss, 100.0 * e.accuracy, elapsed.count());
        std::fflush(stdout);
        // Flushed per epoch, so an interrupted run keeps its log.
        csv << epoch << ',' << t.loss << ',' << t.accuracy << ',' << e.loss << ',' << e.accuracy
            << ',' << elapsed.count() << std::endl;
    }
    if (!csv) {
        return fail("writing " + stem + ".csv failed");
    }
    if (const auto error = save_weights(stem + ".gfw", net.parameters())) {
        return fail(error->message);
    }
    std::printf("saved %s.csv and %s.gfw\n", stem.c_str(), stem.c_str());
}
