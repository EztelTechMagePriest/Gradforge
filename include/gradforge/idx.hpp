#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "gradforge/result.hpp"

namespace gradforge {

// IDX is MNIST's file format: the bytes 0, 0, <type>, <rank>, then one big-endian uint32 per
// dimension, then the elements in row-major order.
struct IdxArray {
    std::vector<std::size_t> dims;
    std::vector<std::uint8_t> data;  // exactly the product of dims
};

// Parses untrusted bytes. Accepts only unsigned-byte elements (type 0x08) with exactly `rank`
// dimensions, and only if the input is exactly as long as its header says.
Result<IdxArray> parse_idx(std::span<const std::uint8_t> bytes, std::uint8_t rank);

}  // namespace gradforge
