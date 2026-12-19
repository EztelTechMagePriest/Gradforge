#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <system_error>
#include <utility>
#include <vector>

#include "gradforge/result.hpp"

namespace gradforge::detail {

// Far above any file this library uses, and low enough that a wrong path cannot exhaust memory.
inline constexpr std::uintmax_t kMaxFileBytes = std::uintmax_t{1} << 30;

inline Result<std::vector<std::uint8_t>> read_file(const std::filesystem::path& path) {
    std::error_code ec;
    // Devices and pipes have no meaningful size and could block or never end.
    if (!std::filesystem::is_regular_file(path, ec)) {
        return Error{path.string() + ": not a readable regular file"};
    }
    const std::uintmax_t size = std::filesystem::file_size(path, ec);
    if (ec) {
        return Error{path.string() + ": " + ec.message()};
    }
    if (size > kMaxFileBytes) {
        return Error{path.string() + ": larger than the 1 GiB limit"};
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    // Also catches a file that shrank after file_size().
    if (!in) {
        return Error{path.string() + ": read failed"};
    }
    return bytes;
}

}  // namespace gradforge::detail
