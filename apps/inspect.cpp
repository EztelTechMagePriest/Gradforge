// Shows what a trained MNIST network gets wrong, and what its first layer looks for.
//   inspect <weights.gfw>
// Reads the test set from data/, writes the first-layer weights next to the weight file as .pgm.

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ios>
#include <numeric>
#include <random>
#include <span>
#include <string>

#include "gradforge/inspect.hpp"
#include "gradforge/mnist.hpp"
#include "gradforge/network.hpp"
#include "gradforge/serialize.hpp"

namespace {

using namespace gradforge;

void print_confusion(const ConfusionMatrix& counts) {
    std::printf("Confusion matrix (rows: true digit, columns: predicted)\n\n    ");
    for (std::size_t c = 0; c < kMnistClasses; ++c) {
        std::printf("%6zu", c);
    }
    std::printf("   recall\n");
    for (std::size_t truth = 0; truth < kMnistClasses; ++truth) {
        const auto& row = counts[truth];
        std::printf("%4zu", truth);
        for (const std::size_t n : row) {
            // Dots for zeros, so that the mistakes stand out.
            n == 0 ? std::printf("     .") : std::printf("%6zu", n);
        }
        const auto total = std::accumulate(row.begin(), row.end(), std::size_t{0});
        if (total > 0) {
            std::printf("  %6.2f%%",
                        100.0 * static_cast<double>(row[truth]) / static_cast<double>(total));
        }
        std::printf("\n");
    }
}

int fail(const std::string& message) {
    std::fprintf(stderr, "error: %s\n", message.c_str());
    return EXIT_FAILURE;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return fail("usage: inspect <weights.gfw>");
    }
    const std::filesystem::path weights = argv[1];
    const auto pgm = std::filesystem::path(weights).replace_extension(".pgm");
    if (pgm == weights) {
        return fail(weights.string() + ": the .pgm output would overwrite the weight file");
    }

    const auto test = load_mnist("data/t10k-images-idx3-ubyte", "data/t10k-labels-idx1-ubyte");
    if (!test) {
        return fail(test.error() + " (run tools/fetch_mnist.sh first)");
    }
    std::mt19937_64 rng(0);  // irrelevant: the initial weights are replaced
    const Network net(kMnistLayers, rng);
    if (const auto error = load_weights(weights, net.parameters())) {
        return fail(error->message);
    }
    const auto predictions = predict(net, test.value());
    if (!predictions) {
        return fail(predictions.error());
    }

    const ConfusionMatrix counts = confusion_matrix(predictions.value());
    std::size_t correct = 0;
    for (std::size_t c = 0; c < kMnistClasses; ++c) {
        correct += counts[c][c];
    }
    print_confusion(counts);
    std::printf("\n%zu of %zu correct\n\nMost confident mistakes\n", correct, test.value().size());

    for (const Prediction& p : most_confident_errors(predictions.value(), 10)) {
        std::printf("\ntest image %zu: labelled %zu, predicted %zu with %.2f%% confidence\n",
                    p.index, p.truth, p.predicted,
                    100.0 * std::exp(static_cast<double>(p.log_confidence)));
        const std::span<const std::uint8_t> pixels = test.value().pixels;
        std::printf("%s", ascii_digit(pixels.subspan(p.index * kMnistPixels, kMnistPixels)).c_str());
    }

    std::ofstream out(pgm, std::ios::binary);
    out << encode_pgm(weight_tiles(net.parameters()[0].data()));
    out.close();  // flushes, so a full disk is noticed here
    if (!out) {
        return fail(pgm.string() + ": write failed");
    }
    std::printf("\nsaved first-layer weights to %s\n", pgm.string().c_str());
}
