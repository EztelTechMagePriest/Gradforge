#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

#include "gradforge/ops.hpp"
#include "gradforge/result.hpp"

// Weight files. All integers little-endian:
//   "GFWT"  u32 version  u32 tensor count
//   per tensor: u32 rank, u64 per dimension, then IEEE-754 float32 elements
//   u32 CRC-32 of everything before it
// The checksum detects corruption, not tampering: anyone can recompute it. So every field is still
// validated after it matches.
namespace gradforge {

[[nodiscard]] std::uint32_t crc32(std::span<const std::uint8_t> bytes);

[[nodiscard]] std::vector<std::uint8_t> encode_weights(std::span<const Var<float>> parameters);
Result<std::vector<Tensor<float>>> decode_weights(std::span<const std::uint8_t> bytes);

// Both return an error, or nothing on success.
// An existing file is replaced only once the new one is completely written, and never by weights
// that load_weights would refuse, such as NaN.
[[nodiscard]] std::optional<Error> save_weights(const std::filesystem::path& path,
                                                std::span<const Var<float>> parameters);
// The file must hold exactly the shapes of `parameters`, which are unchanged on error.
[[nodiscard]] std::optional<Error> load_weights(const std::filesystem::path& path,
                                                std::span<const Var<float>> parameters);

}  // namespace gradforge
