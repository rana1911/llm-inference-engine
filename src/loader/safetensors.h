#pragma once
// safetensors.h — load a .safetensors file as named, zero-copy Tensor views.
//
// File format (https://huggingface.co/docs/safetensors):
//
//   [ 8 bytes ]  N = header size, unsigned 64-bit little-endian
//   [ N bytes ]  JSON header, e.g.
//                  { "wte.weight": { "dtype": "F32", "shape": [50257, 768],
//                                    "data_offsets": [0, 154389504] },
//                    ...,
//                    "__metadata__": { "format": "pt" } }      <- optional
//   [ rest    ]  raw tensor bytes; data_offsets are relative to the START of
//                this region (i.e. file offset 8 + N), as [begin, end).
//
// Design:
//   * The file is memory-mapped once (MmapFile). Every tensor is a VIEW into
//     that mapping: loading 500 MB of weights copies nothing.
//   * SafeTensors owns the mapping, so the views stay valid exactly as long as
//     the SafeTensors object lives. Keep it alive for the whole program.
//   * Move-only (like MmapFile and Tensor). Moving keeps the same mapping, so
//     views stay valid after a move.
//   * Everything in the header is validated (offsets in range, byte size
//     matches shape x dtype, alignment), with errors that name the tensor.
//   * Supported dtypes: F32, F16, BF16, I8 (what our Tensor supports).
//     Use to_f32() to convert F16/BF16 weights (e.g. SmolLM2) to F32.

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "../core/mmap_file.h"
#include "../core/tensor.h"

namespace engine {

// Thrown for malformed files; the message names the file and the problem.
class SafeTensorsError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class SafeTensors {
public:
    // Maps and parses the file. Throws SafeTensorsError (bad format) or
    // std::system_error (file can't be opened/mapped).
    explicit SafeTensors(const std::string& path);

    SafeTensors(const SafeTensors&) = delete;
    SafeTensors& operator=(const SafeTensors&) = delete;
    SafeTensors(SafeTensors&&) noexcept = default;
    SafeTensors& operator=(SafeTensors&&) noexcept = default;

    // ---- Lookup ---------------------------------------------------------------

    bool contains(const std::string& name) const { return tensors_.count(name) != 0; }

    // The tensor: a non-owning view into the mapped file, or, if the file stores it
    // at an unaligned address, an aligned copy owned by this object. Either way it
    // stays valid as long as this SafeTensors does. Throws SafeTensorsError listing
    // similar names if `name` doesn't exist.
    const Tensor& get(const std::string& name) const;

    // Tensor names in the order their data appears in the file.
    const std::vector<std::string>& names() const { return names_; }
    size_t size() const { return names_.size(); }

    // The optional "__metadata__" entries (string -> string).
    const std::map<std::string, std::string>& metadata() const { return metadata_; }

    // ---- Info -------------------------------------------------------------------

    const std::string& path() const { return file_.path(); }
    uint64_t header_size() const { return header_size_; }
    size_t file_size() const { return file_.size(); }
    // Total number of parameters (elements) across all tensors.
    int64_t total_elements() const;
    // How many tensors were unaligned in the file and had to be copied (0 = all zero-copy).
    size_t copied_tensors() const { return copied_tensors_; }

    // One line per tensor: "wte.weight  [50257, 768] F32", plus a total.
    std::string summary() const;

    // Start reading the whole file from disk in the background (optional).
    void prefetch() const { file_.prefetch(); }

private:
    MmapFile file_;
    uint64_t header_size_ = 0;
    size_t copied_tensors_ = 0;
    std::unordered_map<std::string, Tensor> tensors_;
    std::vector<std::string> names_;
    std::map<std::string, std::string> metadata_;
};

// ---- dtype conversion helpers -------------------------------------------------

// Convert one 16-bit float to 32-bit float (bit-exact, handles subnormals,
// infinities and NaN).
float bf16_to_f32(uint16_t bits);
float f16_to_f32(uint16_t bits);

// Return an OWNING F32 copy of `t` (F32 input is copied as-is; F16/BF16 are
// converted). Use for models stored in 16-bit, e.g. SmolLM2.
Tensor to_f32(const Tensor& t);

// Compile-time checks (fail the build, not a test, if someone breaks them):
//   * SafeTensors is move-only: it owns the mapped weights file.
//   * Its moves are noexcept: std::vector, when it grows, prefers moves that can't throw
//     (Effective Modern C++, Item 14).
static_assert(!std::is_copy_constructible_v<SafeTensors> && !std::is_copy_assignable_v<SafeTensors>,
              "SafeTensors must be move-only");
static_assert(std::is_nothrow_move_constructible_v<SafeTensors> &&
                  std::is_nothrow_move_assignable_v<SafeTensors>,
              "SafeTensors moves must be noexcept");

}  // namespace engine