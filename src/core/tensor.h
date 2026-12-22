#pragma once
// tensor.h — the basic multi-dimensional array type for llm-engine.
//
// Design (week 1):
//   * Contiguous, row-major data (the last dimension changes fastest).
//   * Up to 4 dimensions, stored in a fixed array (no heap allocation for the shape).
//   * A Tensor either OWNS its memory (allocated, 64-byte aligned for SIMD later)
//     or is a VIEW into memory owned by someone else (e.g. the mmap'd weights file).
//   * Move-only: copying an owning tensor by accident would copy megabytes, so
//     copies are disabled. Use view() to get a cheap non-owning handle.

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace engine {

enum class DType : uint8_t { F32, F16, BF16, I8 };

inline constexpr size_t dtype_size(DType t) {
    switch (t) {
        case DType::F32:  return 4;
        case DType::F16:  return 2;
        case DType::BF16: return 2;
        case DType::I8:   return 1;
    }
    return 0;
}

inline const char* dtype_name(DType t) {
    switch (t) {
        case DType::F32:  return "F32";
        case DType::F16:  return "F16";
        case DType::BF16: return "BF16";
        case DType::I8:   return "I8";
    }
    return "?";
}

inline constexpr size_t kMaxDims  = 4;
inline constexpr size_t kAlignment = 64;  // cache-line size; also enough for AVX2/AVX-512

// Frees memory allocated with ::operator new[](bytes, std::align_val_t{kAlignment}).
struct AlignedDeleter {
    void operator()(std::byte* p) const noexcept {
        ::operator delete[](p, std::align_val_t{kAlignment});
    }
};

class Tensor {
public:
    using Shape = std::array<int64_t, kMaxDims>;

    // An empty tensor (no data, ndim 0).
    Tensor() = default;

    // ---- Factories -------------------------------------------------------

    // Allocate a new, zero-filled tensor that owns its (aligned) memory.
    static Tensor zeros(std::initializer_list<int64_t> shape, DType dtype = DType::F32) {
        return zeros_impl(shape, dtype);
    }

    // Same, but with the shape given as a runtime list (used by the safetensors loader).
    static Tensor zeros(std::span<const int64_t> shape, DType dtype) {
        return zeros_impl(shape, dtype);
    }

private:
    template <typename Range>
    static Tensor zeros_impl(const Range& shape, DType dtype) {
        Tensor t;
        t.set_shape(shape);
        t.dtype_ = dtype;
        const size_t bytes = t.nbytes();
        if (bytes > 0) {
            std::byte* p = static_cast<std::byte*>(
                ::operator new[](bytes, std::align_val_t{kAlignment}));
            std::memset(p, 0, bytes);
            t.owned_.reset(p);
            t.data_ = p;
        }
        return t;
    }

public:
    // Wrap existing memory WITHOUT taking ownership (e.g. weights inside an mmap).
    // The caller must keep that memory alive for as long as the view is used.
    static Tensor view_of(void* data, std::initializer_list<int64_t> shape,
                          DType dtype = DType::F32) {
        Tensor t;
        t.set_shape(shape);
        t.dtype_ = dtype;
        t.data_ = static_cast<std::byte*>(data);
        return t;
    }

    // Same, but with the shape given as a runtime list (used by the safetensors loader).
    static Tensor view_of(void* data, std::span<const int64_t> shape, DType dtype) {
        Tensor t;
        t.set_shape(shape);
        t.dtype_ = dtype;
        t.data_ = static_cast<std::byte*>(data);
        return t;
    }

    // ---- Move-only ---------------------------------------------------------

    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    // Moves transfer the data and leave the source EMPTY (no dangling pointer).
    // A defaulted move would copy data_ and leave the source pointing at memory
    // it no longer owns.
    Tensor(Tensor&& other) noexcept
        : shape_(other.shape_), ndim_(other.ndim_), dtype_(other.dtype_),
          data_(other.data_), owned_(std::move(other.owned_)) {
        other.reset_to_empty();
    }
    Tensor& operator=(Tensor&& other) noexcept {
        if (this != &other) {
            shape_ = other.shape_;
            ndim_ = other.ndim_;
            dtype_ = other.dtype_;
            data_ = other.data_;
            owned_ = std::move(other.owned_);  // frees our old memory, if we owned any
            other.reset_to_empty();
        }
        return *this;
    }
    ~Tensor() = default;

    // A cheap non-owning handle to the same data. The original must outlive it.
    Tensor view() const {
        Tensor t;
        t.shape_ = shape_;
        t.ndim_ = ndim_;
        t.dtype_ = dtype_;
        t.data_ = data_;
        return t;
    }

    // ---- Shape info ----------------------------------------------------------

    size_t ndim() const { return ndim_; }
    DType dtype() const { return dtype_; }
    bool owns_data() const { return owned_ != nullptr; }
    bool empty() const { return data_ == nullptr; }

    int64_t size(size_t dim) const {
        assert(dim < ndim_);
        return shape_[dim];
    }

    // Total number of elements.
    int64_t numel() const {
        if (ndim_ == 0) return 0;
        int64_t n = 1;
        for (size_t i = 0; i < ndim_; ++i) n *= shape_[i];
        return n;
    }

    size_t nbytes() const { return static_cast<size_t>(numel()) * dtype_size(dtype_); }

    // Row-major stride (in elements) of a dimension: product of the sizes after it.
    int64_t stride(size_t dim) const {
        assert(dim < ndim_);
        int64_t s = 1;
        for (size_t i = dim + 1; i < ndim_; ++i) s *= shape_[i];
        return s;
    }

    // Reinterpret with a new shape (same number of elements). Returns a view.
    Tensor reshape(std::initializer_list<int64_t> new_shape) const {
        Tensor t = view();
        t.set_shape(new_shape);
        if (t.numel() != numel())
            throw std::invalid_argument("reshape: element count mismatch");
        return t;
    }

    // ---- Data access -----------------------------------------------------------

    void* raw() { return data_; }
    const void* raw() const { return data_; }

    // Typed pointer, e.g. t.data<float>(). Checks the dtype in debug builds.
    template <typename T>
    T* data() {
        assert(dtype_matches<T>());
        return reinterpret_cast<T*>(data_);
    }
    template <typename T>
    const T* data() const {
        assert(dtype_matches<T>());
        return reinterpret_cast<const T*>(data_);
    }

    // All elements as a span, e.g. for (float v : t.span<float>()).
    template <typename T>
    std::span<T> span() { return {data<T>(), static_cast<size_t>(numel())}; }
    template <typename T>
    std::span<const T> span() const { return {data<T>(), static_cast<size_t>(numel())}; }

    // Element access for float tensors (handy in tests; use raw pointers in hot loops).
    float& at(int64_t i) { return data<float>()[flat_index({i})]; }
    float& at(int64_t i, int64_t j) { return data<float>()[flat_index({i, j})]; }
    float& at(int64_t i, int64_t j, int64_t k) {
        return data<float>()[flat_index({i, j, k})];
    }
    float at(int64_t i) const { return data<float>()[flat_index({i})]; }
    float at(int64_t i, int64_t j) const { return data<float>()[flat_index({i, j})]; }
    float at(int64_t i, int64_t j, int64_t k) const {
        return data<float>()[flat_index({i, j, k})];
    }

    // Row i of a 2-D float tensor, as a span (e.g. one token's embedding vector).
    std::span<float> row(int64_t i) {
        assert(ndim_ == 2 && i >= 0 && i < shape_[0]);
        return {data<float>() + i * shape_[1], static_cast<size_t>(shape_[1])};
    }
    std::span<const float> row(int64_t i) const {
        assert(ndim_ == 2 && i >= 0 && i < shape_[0]);
        return {data<float>() + i * shape_[1], static_cast<size_t>(shape_[1])};
    }

    // "[768, 2304] F32" — useful for printing what the loader found.
    std::string describe() const {
        std::string s = "[";
        for (size_t i = 0; i < ndim_; ++i) {
            if (i) s += ", ";
            s += std::to_string(shape_[i]);
        }
        s += "] ";
        s += dtype_name(dtype_);
        return s;
    }

private:
    void reset_to_empty() noexcept {
        shape_.fill(0);
        ndim_ = 0;
        dtype_ = DType::F32;
        data_ = nullptr;
    }

    // Flat index for at(): checks bounds (including negatives) in debug builds.
    int64_t flat_index(std::initializer_list<int64_t> idx) const {
        assert(idx.size() == ndim_ && "wrong number of indices");
        int64_t flat = 0;
        size_t d = 0;
        for (int64_t i : idx) {
            assert(i >= 0 && i < shape_[d] && "index out of bounds");
            flat = flat * shape_[d] + i;
            ++d;
        }
        return flat;
    }

    template <typename T>
    bool dtype_matches() const {
        if constexpr (std::is_same_v<T, float>) return dtype_ == DType::F32;
        else if constexpr (std::is_same_v<T, int8_t>) return dtype_ == DType::I8;
        else if constexpr (std::is_same_v<T, uint16_t>)
            return dtype_ == DType::F16 || dtype_ == DType::BF16;
        else return true;  // e.g. std::byte: raw access is always allowed
    }

    template <typename Range>
    void set_shape(const Range& dims) {
        if (dims.size() > kMaxDims)
            throw std::invalid_argument("Tensor supports at most 4 dimensions");
        shape_.fill(0);
        ndim_ = 0;
        for (int64_t d : dims) {
            if (d < 0) throw std::invalid_argument("negative dimension");
            shape_[ndim_++] = d;
        }
    }

    Shape shape_{};
    size_t ndim_ = 0;
    DType dtype_ = DType::F32;
    std::byte* data_ = nullptr;                          // what we read/write
    std::unique_ptr<std::byte[], AlignedDeleter> owned_; // non-null only if we own it
};

// Compile-time checks (fail the build, not a test, if someone breaks them):
//   * Tensor is move-only: it owns or views memory (a copy would share or double-free it).
//   * Its moves are noexcept: std::vector, when it grows, prefers moves that can't throw
//     (Effective Modern C++, Item 14).
static_assert(!std::is_copy_constructible_v<Tensor> && !std::is_copy_assignable_v<Tensor>,
              "Tensor must be move-only");
static_assert(std::is_nothrow_move_constructible_v<Tensor> &&
                  std::is_nothrow_move_assignable_v<Tensor>,
              "Tensor moves must be noexcept");

}  // namespace engine