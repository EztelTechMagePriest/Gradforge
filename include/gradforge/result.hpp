#pragma once

#include <string>
#include <utility>
#include <variant>

namespace gradforge {

struct Error {
    std::string message;
};

// A value or an explanation of why there is none; a minimal stand-in for C++23's std::expected.
// Used for bad files, which are expected. Programming errors such as shape mismatches throw.
template <typename T>
class [[nodiscard]] Result {
public:
    Result(T value) : state_(std::move(value)) {}
    Result(Error error) : state_(std::move(error)) {}

    [[nodiscard]] explicit operator bool() const { return std::holds_alternative<T>(state_); }
    // Both throw std::bad_variant_access when misused, rather than being undefined.
    [[nodiscard]] T& value() { return std::get<T>(state_); }
    [[nodiscard]] const T& value() const { return std::get<T>(state_); }
    [[nodiscard]] const std::string& error() const { return std::get<Error>(state_).message; }

private:
    std::variant<T, Error> state_;
};

}  // namespace gradforge
