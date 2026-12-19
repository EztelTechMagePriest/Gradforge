#include "gradforge/serialize.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <fstream>
#include <ios>
#include <limits>
#include <system_error>
#include <utility>

#include "file_io.hpp"

namespace gradforge {

namespace {

constexpr std::array<std::uint8_t, 4> kMagic{'G', 'F', 'W', 'T'};
constexpr std::uint32_t kVersion = 1;
constexpr std::uint32_t kMaxRank = 8;
// A Tensor object is many times larger than the few bytes a tiny one takes in a file, so without a
// limit a forged file could use far more memory than its own size.
constexpr std::uint32_t kMaxTensors = 4096;

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

template <std::unsigned_integral U>
void put(std::vector<std::uint8_t>& out, U value) {
    for (std::size_t i = 0; i < sizeof(U); ++i) {
        out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
    }
}

// Reads little-endian integers and never past the end: every read reports whether it fitted.
class Reader {
public:
    explicit Reader(std::span<const std::uint8_t> bytes) : rest_(bytes) {}

    template <std::unsigned_integral U>
    [[nodiscard]] bool read(U& value) {
        if (rest_.size() < sizeof(U)) {
            return false;
        }
        value = 0;
        for (std::size_t i = 0; i < sizeof(U); ++i) {
            value |= static_cast<U>(static_cast<U>(rest_[i]) << (8 * i));
        }
        rest_ = rest_.subspan(sizeof(U));
        return true;
    }
    [[nodiscard]] std::size_t remaining() const { return rest_.size(); }

private:
    std::span<const std::uint8_t> rest_;
};

constexpr std::array<std::uint32_t, 256> kCrcTable = [] {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < table.size(); ++i) {
        std::uint32_t c = i;
        for (int bit = 0; bit < 8; ++bit) {
            c = (c >> 1U) ^ ((c & 1U) != 0 ? 0xEDB88320U : 0U);
        }
        table[i] = c;
    }
    return table;
}();

}  // namespace

std::uint32_t crc32(std::span<const std::uint8_t> bytes) {
    std::uint32_t crc = 0xFFFFFFFFU;
    for (const std::uint8_t b : bytes) {
        crc = (crc >> 8U) ^ kCrcTable[(crc ^ b) & 0xFFU];
    }
    return ~crc;
}

std::vector<std::uint8_t> encode_weights(std::span<const Var<float>> parameters) {
    std::vector<std::uint8_t> out(kMagic.begin(), kMagic.end());
    put(out, kVersion);
    put(out, static_cast<std::uint32_t>(parameters.size()));
    for (const Var<float>& p : parameters) {
        put(out, static_cast<std::uint32_t>(p.data().rank()));
        for (const std::size_t dim : p.data().shape()) {
            put(out, static_cast<std::uint64_t>(dim));
        }
        for (const float v : p.data().data()) {
            put(out, std::bit_cast<std::uint32_t>(v));
        }
    }
    put(out, crc32(out));
    return out;
}

Result<std::vector<Tensor<float>>> decode_weights(std::span<const std::uint8_t> bytes) {
    constexpr std::size_t kCrcSize = sizeof(std::uint32_t);
    if (bytes.size() < kMagic.size() + kCrcSize ||
        !std::ranges::equal(bytes.first(kMagic.size()), kMagic)) {
        return Error{"weights: not a gradforge weight file"};
    }
    const auto body = bytes.first(bytes.size() - kCrcSize);
    std::uint32_t stored_crc = 0;
    if (!Reader(bytes.last(kCrcSize)).read(stored_crc) || stored_crc != crc32(body)) {
        return Error{"weights: checksum mismatch, the file is corrupt"};
    }

    Reader reader(body.subspan(kMagic.size()));
    std::uint32_t version = 0;
    std::uint32_t count = 0;
    if (!reader.read(version) || version != kVersion) {
        return Error{"weights: unsupported version"};
    }
    if (!reader.read(count) || count > kMaxTensors) {
        return Error{"weights: bad tensor count"};
    }

    std::vector<Tensor<float>> tensors;
    for (std::uint32_t t = 0; t < count; ++t) {
        std::uint32_t rank = 0;
        if (!reader.read(rank) || rank > kMaxRank) {
            return Error{"weights: bad tensor rank"};
        }
        Shape shape(rank);
        std::size_t elements = 1;
        for (std::size_t& dim : shape) {
            std::uint64_t value = 0;
            // Comparing with what is left in the file bounds both the product and the allocation.
            if (!reader.read(value) || value == 0 ||
                value > reader.remaining() / sizeof(float) / elements) {
                return Error{"weights: bad tensor dimension"};
            }
            dim = static_cast<std::size_t>(value);
            elements *= dim;
        }
        std::vector<float> data(elements);
        for (float& v : data) {
            std::uint32_t bits = 0;
            if (!reader.read(bits)) {
                return Error{"weights: truncated tensor data"};
            }
            v = std::bit_cast<float>(bits);
            // Only a diverged or forged network has these, and they poison every later result.
            if (!std::isfinite(v)) {
                return Error{"weights: NaN or infinite value"};
            }
        }
        tensors.emplace_back(std::move(shape), std::move(data));
    }
    if (reader.remaining() != 0) {
        return Error{"weights: unexpected data after the last tensor"};
    }
    return tensors;
}

std::optional<Error> save_weights(const std::filesystem::path& path,
                                  std::span<const Var<float>> parameters) {
    const std::vector<std::uint8_t> bytes = encode_weights(parameters);
    // Otherwise a diverged run would replace good weights with a file that cannot be loaded.
    if (const auto readable = decode_weights(bytes); !readable) {
        return Error{path.string() + ": not saved: " + readable.error()};
    }
    std::filesystem::path temporary = path;
    temporary += ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        out.close();  // flushes, so a full disk is noticed here
        if (!out) {
            return Error{temporary.string() + ": write failed"};
        }
    }
    std::error_code ec;
    std::filesystem::rename(temporary, path, ec);
    if (ec) {
        return Error{path.string() + ": " + ec.message()};
    }
    return std::nullopt;
}

std::optional<Error> load_weights(const std::filesystem::path& path,
                                  std::span<const Var<float>> parameters) {
    const auto bytes = detail::read_file(path);
    if (!bytes) {
        return Error{bytes.error()};
    }
    const auto tensors = decode_weights(bytes.value());
    if (!tensors) {
        return Error{path.string() + ": " + tensors.error()};
    }
    const auto same_shape = [](const Tensor<float>& t, const Var<float>& p) {
        return t.shape() == p.data().shape();
    };
    if (!std::ranges::equal(tensors.value(), parameters, same_shape)) {
        return Error{path.string() + ": tensor shapes do not match this network"};
    }
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        Var<float> target = parameters[i];  // a handle: this aliases the network's tensor
        std::ranges::copy(tensors.value()[i].data(), target.mutable_data().begin());
    }
    return std::nullopt;
}

}  // namespace gradforge
