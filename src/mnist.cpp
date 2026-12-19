#include "gradforge/mnist.hpp"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <utility>

#include "file_io.hpp"
#include "gradforge/idx.hpp"

namespace gradforge {

namespace {

Result<IdxArray> load_idx(const std::filesystem::path& path, std::uint8_t rank) {
    const auto bytes = detail::read_file(path);
    if (!bytes) {
        return Error{bytes.error()};
    }
    auto parsed = parse_idx(bytes.value(), rank);
    if (!parsed) {
        return Error{path.string() + ": " + parsed.error()};
    }
    return parsed;
}

}  // namespace

Result<MnistSet> load_mnist(const std::filesystem::path& images,
                            const std::filesystem::path& labels) {
    auto image_file = load_idx(images, 3);
    if (!image_file) {
        return Error{image_file.error()};
    }
    auto label_file = load_idx(labels, 1);
    if (!label_file) {
        return Error{label_file.error()};
    }
    const auto& dims = image_file.value().dims;
    const auto& raw_labels = label_file.value().data;
    if (dims[1] != kMnistSide || dims[2] != kMnistSide) {
        return Error{images.string() + ": images are not 28x28"};
    }
    if (dims[0] != raw_labels.size()) {
        return Error{"MNIST: image and label counts differ"};
    }
    if (raw_labels.empty()) {
        return Error{"MNIST: data set is empty"};
    }
    if (std::ranges::any_of(raw_labels, [](std::uint8_t l) { return l >= kMnistClasses; })) {
        return Error{labels.string() + ": label out of range"};
    }
    return MnistSet{std::move(image_file.value().data), {raw_labels.begin(), raw_labels.end()}};
}

Tensor<float> image_batch(const MnistSet& set, std::span<const std::size_t> indices) {
    Tensor<float> batch({indices.size(), kMnistPixels});
    auto out = batch.data().begin();
    for (const std::size_t index : indices) {
        if (index >= set.size()) {
            throw std::out_of_range("image_batch: no such image");
        }
        const auto image = std::span(set.pixels).subspan(index * kMnistPixels, kMnistPixels);
        out = std::ranges::transform(image, out, [](std::uint8_t p) {
                  return static_cast<float>(p) / 255.0F;
              }).out;
    }
    return batch;
}

std::vector<std::size_t> label_batch(const MnistSet& set, std::span<const std::size_t> indices) {
    std::vector<std::size_t> batch;
    batch.reserve(indices.size());
    std::ranges::transform(indices, std::back_inserter(batch),
                           [&](std::size_t i) { return set.labels.at(i); });
    return batch;
}

}  // namespace gradforge
