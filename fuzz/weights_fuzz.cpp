// libFuzzer harness for the weight file parser. The checksum is computed here: random input would
// almost never get past it, which would leave the rest of the parser untested.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

#include "gradforge/serialize.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    using namespace gradforge;
    std::vector<std::uint8_t> bytes(data, data + size);
    const std::uint32_t crc = crc32(bytes);
    for (const unsigned shift : {0U, 8U, 16U, 24U}) {
        bytes.push_back(static_cast<std::uint8_t>(crc >> shift));
    }
    auto decoded = decode_weights(bytes);
    if (!decoded) {
        return 0;
    }
    std::vector<Var<float>> parameters;
    for (Tensor<float>& tensor : decoded.value()) {
        if (!std::ranges::all_of(tensor.data(), [](float v) { return std::isfinite(v); })) {
            std::abort();
        }
        parameters.emplace_back(std::move(tensor));
    }
    // The format has one encoding per value, so any misread field shows up as a difference.
    if (encode_weights(parameters) != bytes) {
        std::abort();
    }
    return 0;
}
