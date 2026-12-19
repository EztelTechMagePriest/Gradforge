#pragma once

#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <vector>

namespace gradforge {

using Shape = std::vector<std::size_t>;

// Dense row-major array. Rank 0 (shape {}) is a scalar with one element.
// Move-only: an accidental copy of a weight matrix is a silent performance bug, so copies have to
// be spelled clone(). A moved-from tensor holds no elements and may only be assigned or destroyed.
template <std::floating_point T>
class Tensor {
public:
    // Zero-filled, so no element is ever uninitialised.
    // Throws std::length_error if the element count does not fit in size_t.
    explicit Tensor(Shape shape);
    // Throws std::invalid_argument if `data` does not match `shape`.
    Tensor(Shape shape, std::vector<T> data);

    Tensor(Tensor&&) noexcept = default;
    Tensor& operator=(Tensor&&) noexcept = default;
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    ~Tensor() = default;

    [[nodiscard]] Tensor clone() const { return Tensor(shape_, data_); }

    [[nodiscard]] const Shape& shape() const { return shape_; }
    // Distance in elements between neighbours along each dimension.
    [[nodiscard]] const std::vector<std::size_t>& strides() const { return strides_; }
    [[nodiscard]] std::size_t rank() const { return shape_.size(); }
    [[nodiscard]] std::size_t size() const { return data_.size(); }

    // Unchecked flat views for kernels.
    [[nodiscard]] std::span<T> data() { return data_; }
    [[nodiscard]] std::span<const T> data() const { return data_; }

    // Checked element access; throws std::out_of_range on a wrong rank or index.
    [[nodiscard]] T& at(std::initializer_list<std::size_t> index) {
        return data_.at(offset(index));
    }
    [[nodiscard]] const T& at(std::initializer_list<std::size_t> index) const {
        return data_.at(offset(index));
    }

private:
    [[nodiscard]] std::size_t offset(std::initializer_list<std::size_t> index) const;

    Shape shape_;
    std::vector<std::size_t> strides_;
    std::vector<T> data_;
};

extern template class Tensor<float>;
extern template class Tensor<double>;

}  // namespace gradforge
