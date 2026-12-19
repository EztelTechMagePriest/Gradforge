#include "gradforge/idx.hpp"

#include <limits>
#include <string>
#include <utility>

namespace gradforge {

namespace {

// Shifts rather than a cast: no alignment assumption, and correct on any host byte order.
std::uint32_t read_be32(std::span<const std::uint8_t, 4> b) {
    return (std::uint32_t{b[0]} << 24U) | (std::uint32_t{b[1]} << 16U) |
           (std::uint32_t{b[2]} << 8U) | std::uint32_t{b[3]};
}

}  // namespace

Result<IdxArray> parse_idx(std::span<const std::uint8_t> bytes, std::uint8_t rank) {
    const std::size_t header = 4 + 4 * std::size_t{rank};
    if (bytes.size() < header) {
        return Error{"IDX: file is shorter than its header"};
    }
    const std::uint32_t expected_magic = 0x0800U | rank;
    if (read_be32(bytes.first<4>()) != expected_magic) {
        return Error{"IDX: wrong magic number (expected unsigned bytes with rank " +
                     std::to_string(rank) + ")"};
    }

    std::vector<std::size_t> dims(rank);
    std::size_t count = 1;
    for (std::size_t d = 0; d < dims.size(); ++d) {
        dims[d] = read_be32(bytes.subspan(4 + 4 * d).first<4>());
        if (dims[d] != 0 && count > std::numeric_limits<std::size_t>::max() / dims[d]) {
            return Error{"IDX: dimension product overflows"};
        }
        count *= dims[d];
    }

    // Checked before copying, so a forged header cannot trigger a huge allocation: memory use is
    // bounded by the size of the file. The subtraction cannot wrap; bytes.size() >= header.
    const auto payload = bytes.subspan(header);
    if (payload.size() != count) {
        return Error{"IDX: header promises " + std::to_string(count) + " bytes but the file has " +
                     std::to_string(payload.size())};
    }
    return IdxArray{std::move(dims), {payload.begin(), payload.end()}};
}

}  // namespace gradforge
