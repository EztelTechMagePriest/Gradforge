#include "gradforge/tensor.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace gradforge {

namespace {

std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::length_error("Tensor: shape product overflows size_t");
    }
    return a * b;
}

std::size_t element_count(const Shape& shape) {
    std::size_t count = 1;
    for (const std::size_t dim : shape) {
        count = checked_mul(count, dim);
    }
    return count;
}

std::vector<std::size_t> row_major_strides(const Shape& shape) {
    std::vector<std::size_t> strides(shape.size());
    std::size_t step = 1;
    for (std::size_t d = shape.size(); d-- > 0;) {
        strides[d] = step;
        step = checked_mul(step, shape[d]);
    }
    return strides;
}

}  // namespace

template <std::floating_point T>
Tensor<T>::Tensor(Shape shape)
    : shape_(std::move(shape)), strides_(row_major_strides(shape_)), data_(element_count(shape_)) {}

template <std::floating_point T>
Tensor<T>::Tensor(Shape shape, std::vector<T> data)
    : shape_(std::move(shape)), strides_(row_major_strides(shape_)), data_(std::move(data)) {
    if (data_.size() != element_count(shape_)) {
        throw std::invalid_argument("Tensor: data size does not match shape");
    }
}

template <std::floating_point T>
std::size_t Tensor<T>::offset(std::initializer_list<std::size_t> index) const {
    if (index.size() != shape_.size()) {
        throw std::out_of_range("Tensor: index rank does not match tensor rank");
    }
    std::size_t result = 0;
    std::size_t d = 0;
    for (const std::size_t i : index) {
        // Per dimension: an overlong column index can still land inside the buffer, just on the
        // wrong row.
        if (i >= shape_[d]) {
            throw std::out_of_range("Tensor: index out of range");
        }
        result += i * strides_[d++];
    }
    return result;
}

template class Tensor<float>;
template class Tensor<double>;

}  // namespace gradforge
