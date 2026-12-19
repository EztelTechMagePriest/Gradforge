// libFuzzer harness for the IDX parser. Sanitizers catch bad memory accesses; the checks below
// catch input that is accepted but should not be.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

#include "gradforge/idx.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    const std::span<const std::uint8_t> bytes(data, size);
    // The ranks MNIST uses, plus 4: three 32-bit dimensions can already overflow size_t.
    for (const std::uint8_t rank : {std::uint8_t{1}, std::uint8_t{3}, std::uint8_t{4}}) {
        const auto result = gradforge::parse_idx(bytes, rank);
        if (!result) {
            continue;
        }
        const auto& array = result.value();
        std::size_t product = 1;
        for (const std::size_t dim : array.dims) {
            // Must not wrap the way a broken parser would, or the two would agree.
            if (__builtin_mul_overflow(product, dim, &product)) {
                std::abort();
            }
        }
        if (array.dims.size() != rank || array.data.size() != product ||
            size != 4 + 4 * std::size_t{rank} + product) {
            std::abort();
        }
    }
    return 0;
}
