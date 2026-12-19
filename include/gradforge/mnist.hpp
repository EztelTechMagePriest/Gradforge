#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

#include "gradforge/result.hpp"
#include "gradforge/tensor.hpp"

namespace gradforge {

inline constexpr std::size_t kMnistSide = 28;
inline constexpr std::size_t kMnistPixels = kMnistSide * kMnistSide;
inline constexpr std::size_t kMnistClasses = 10;

// The architecture that apps/mnist trains and apps/inspect loads.
inline constexpr std::array<std::size_t, 4> kMnistLayers{kMnistPixels, 128, 64, kMnistClasses};

struct MnistSet {
    std::vector<std::uint8_t> pixels;  // labels.size() images of kMnistPixels bytes each
    std::vector<std::size_t> labels;   // each < kMnistClasses

    [[nodiscard]] std::size_t size() const { return labels.size(); }
};

// Both files are untrusted: image size, matching counts and label range are all verified.
Result<MnistSet> load_mnist(const std::filesystem::path& images,
                            const std::filesystem::path& labels);

// (indices.size(), kMnistPixels) tensor scaled to [0, 1]. Throws std::out_of_range on a bad index.
[[nodiscard]] Tensor<float> image_batch(const MnistSet& set, std::span<const std::size_t> indices);
[[nodiscard]] std::vector<std::size_t> label_batch(const MnistSet& set,
                                                   std::span<const std::size_t> indices);

}  // namespace gradforge
