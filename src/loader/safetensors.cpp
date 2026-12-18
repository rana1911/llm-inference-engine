#include "safetensors.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <sstream>

#include <nlohmann/json.hpp>

namespace engine {

namespace {

// A real header is a few hundred KB at most; refuse absurd sizes so a corrupt
// file fails fast instead of trying to parse gigabytes of garbage.
constexpr uint64_t kMaxHeaderSize = 100ull * 1024 * 1024;  // 100 MB

[[noreturn]] void fail(const std::string& path, const std::string& what) {
    throw SafeTensorsError("SafeTensors: '" + path + "': " + what);
}

// Read a little-endian uint64 from the start of the file. memcpy avoids
// unaligned/aliasing issues; the byte swap makes it correct on any CPU.
uint64_t read_u64_le(const std::byte* p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof v);
    if constexpr (std::endian::native == std::endian::big) {
        v = __builtin_bswap64(v);
    }
    return v;
}

bool parse_dtype(const std::string& s, DType& out) {
    if (s == "F32")  { out = DType::F32;  return true; }
    if (s == "F16")  { out = DType::F16;  return true; }
    if (s == "BF16") { out = DType::BF16; return true; }
    if (s == "I8")   { out = DType::I8;   return true; }
    return false;  // F64, I64, U8, BOOL, F8_*, ... are valid safetensors but unsupported here
}

// Multiply with overflow detection (a corrupt shape could overflow int64).
bool mul_overflows(uint64_t a, uint64_t b, uint64_t& out) {
    return __builtin_mul_overflow(a, b, &out);
}

}  // namespace

SafeTensors::SafeTensors(const std::string& path) : file_(path) {
    using nlohmann::json;
    const size_t fsize = file_.size();

    // ---- 1. Header length -------------------------------------------------------
    if (fsize < 8) fail(path, "file too small (" + std::to_string(fsize) + " bytes) to be safetensors");
    header_size_ = read_u64_le(file_.data());
    if (header_size_ < 2 || header_size_ > kMaxHeaderSize)
        fail(path, "implausible header size " + std::to_string(header_size_) +
                       " (corrupt file, or not safetensors?)");
    if (header_size_ > fsize - 8)
        fail(path, "header size " + std::to_string(header_size_) + " exceeds file size " +
                       std::to_string(fsize) + " (truncated download?)");

    const char* header_begin = reinterpret_cast<const char*>(file_.data()) + 8;
    const std::byte* data_begin = file_.data() + 8 + header_size_;
    const uint64_t data_size = fsize - 8 - header_size_;

    // ---- 2. Parse JSON ------------------------------------------------------------
    json header;
    try {
        header = json::parse(header_begin, header_begin + header_size_);
    } catch (const json::parse_error& e) {
        fail(path, std::string("invalid JSON header: ") + e.what());
    }
    if (!header.is_object()) fail(path, "JSON header is not an object");

    // ---- 3. Build a Tensor view for every entry -------------------------------------
    // Collect (begin offset, name) so names() can follow file order.
    std::vector<std::pair<uint64_t, std::string>> order;

    for (const auto& [name, info] : header.items()) {
        if (name == "__metadata__") {
            if (!info.is_object()) fail(path, "__metadata__ is not an object");
            for (const auto& [k, v] : info.items()) {
                if (!v.is_string()) fail(path, "__metadata__['" + k + "'] is not a string");
                metadata_[k] = v.get<std::string>();
            }
            continue;
        }
        const std::string where = "tensor '" + name + "'";
        if (!info.is_object() || !info.contains("dtype") || !info.contains("shape") ||
            !info.contains("data_offsets"))
            fail(path, where + ": entry must have dtype, shape and data_offsets");

        // dtype
        if (!info["dtype"].is_string()) fail(path, where + ": dtype is not a string");
        const std::string dtype_str = info["dtype"].get<std::string>();
        DType dtype;
        if (!parse_dtype(dtype_str, dtype))
            fail(path, where + ": unsupported dtype '" + dtype_str + "' (supported: F32, F16, BF16, I8)");

        // shape
        const json& jshape = info["shape"];
        if (!jshape.is_array()) fail(path, where + ": shape is not an array");
        std::vector<int64_t> shape;
        uint64_t numel = 1;
        for (const json& d : jshape) {
            if (!d.is_number_unsigned()) fail(path, where + ": shape entries must be non-negative integers");
            const uint64_t dim = d.get<uint64_t>();
            if (dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
                mul_overflows(numel, dim, numel))
                fail(path, where + ": shape is too large");
            shape.push_back(static_cast<int64_t>(dim));
        }
        // A scalar (shape []) has one element; Tensor needs at least one dimension.
        if (shape.empty()) shape.push_back(1);
        if (shape.size() > kMaxDims)
            fail(path, where + ": has " + std::to_string(shape.size()) +
                           " dimensions; Tensor supports at most " + std::to_string(kMaxDims));

        // data_offsets
        const json& joff = info["data_offsets"];
        if (!joff.is_array() || joff.size() != 2 || !joff[0].is_number_unsigned() ||
            !joff[1].is_number_unsigned())
            fail(path, where + ": data_offsets must be [begin, end]");
        const uint64_t begin = joff[0].get<uint64_t>();
        const uint64_t end = joff[1].get<uint64_t>();
        if (begin > end || end > data_size)
            fail(path, where + ": data_offsets [" + std::to_string(begin) + ", " + std::to_string(end) +
                           ") out of range (data section is " + std::to_string(data_size) + " bytes)");

        uint64_t expected_bytes;
        if (mul_overflows(numel, dtype_size(dtype), expected_bytes) || expected_bytes != end - begin)
            fail(path, where + ": byte size " + std::to_string(end - begin) +
                           " doesn't match shape x dtype (" + std::to_string(numel) + " x " +
                           std::to_string(dtype_size(dtype)) + " bytes)");

        // Alignment: reading a float from an address that isn't a multiple of 4 is
        // undefined behavior in C++ (and breaks aligned SIMD loads later). Most files
        // are aligned, but older ones are not: the original GPT-2 file's header length
        // isn't padded, so its whole data section starts at an odd offset.
        const std::byte* start = data_begin + begin;
        const auto shape_span = std::span<const int64_t>(shape);
        Tensor t;
        if (reinterpret_cast<uintptr_t>(start) % dtype_size(dtype) == 0) {
            // Zero-copy view. const_cast: Tensor::view_of takes a non-const pointer;
            // the mapping is read-only, so any accidental write crashes immediately.
            t = Tensor::view_of(const_cast<std::byte*>(start), shape_span, dtype);
        } else {
            // Unaligned in the file: copy it once into 64-byte-aligned memory that the
            // Tensor owns. memcpy is allowed to read from any address.
            t = Tensor::zeros(shape_span, dtype);
            if (t.nbytes() > 0) std::memcpy(t.raw(), start, t.nbytes());
            ++copied_tensors_;
        }
        tensors_.emplace(name, std::move(t));
        order.emplace_back(begin, name);
    }

    std::sort(order.begin(), order.end());
    names_.reserve(order.size());
    for (auto& [off, n] : order) names_.push_back(std::move(n));
}

const Tensor& SafeTensors::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it != tensors_.end()) return it->second;

    // Helpful error: list names that share a part with the requested one.
    std::string hint;
    const std::string key = name.substr(name.rfind('.') == std::string::npos ? 0 : name.rfind('.') + 1);
    int shown = 0;
    for (const auto& n : names_) {
        if (n.find(key) != std::string::npos && shown < 5) {
            hint += (shown++ ? ", " : "") + n;
        }
    }
    throw SafeTensorsError("SafeTensors: '" + path() + "': no tensor named '" + name + "'" +
                           (hint.empty() ? "" : " (similar: " + hint + ")"));
}

int64_t SafeTensors::total_elements() const {
    int64_t total = 0;
    for (const auto& [n, t] : tensors_) total += t.numel();
    return total;
}

std::string SafeTensors::summary() const {
    std::ostringstream os;
    size_t width = 0;
    for (const auto& n : names_) width = std::max(width, n.size());
    for (const auto& n : names_) {
        os << n << std::string(width - n.size() + 2, ' ') << get(n).describe() << '\n';
    }
    os << names_.size() << " tensors, " << total_elements() << " parameters, "
       << file_.size() / (1024.0 * 1024.0) << " MB\n";
    if (copied_tensors_ > 0)
        os << "note: " << copied_tensors_ << " of " << names_.size()
           << " tensors are stored unaligned in the file, so they were copied into "
              "aligned memory instead of being used in place\n";
    return os.str();
}

// ---- dtype conversion -------------------------------------------------------------

float bf16_to_f32(uint16_t bits) {
    // bfloat16 is just the top 16 bits of a float32.
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    return std::bit_cast<float>(u);
}

float f16_to_f32(uint16_t h) {
    // IEEE half: 1 sign bit, 5 exponent bits (bias 15), 10 mantissa bits.
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;  // +-0
        } else {
            // Subnormal: normalize the mantissa.
            exp = 127 - 15 + 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FF;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);  // inf or NaN
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

Tensor to_f32(const Tensor& t) {
    // Build an owning tensor with the same shape.
    Tensor out;
    switch (t.ndim()) {
        case 1: out = Tensor::zeros({t.size(0)}); break;
        case 2: out = Tensor::zeros({t.size(0), t.size(1)}); break;
        case 3: out = Tensor::zeros({t.size(0), t.size(1), t.size(2)}); break;
        case 4: out = Tensor::zeros({t.size(0), t.size(1), t.size(2), t.size(3)}); break;
        default: throw std::invalid_argument("to_f32: tensor has no dimensions");
    }
    float* dst = out.data<float>();
    const int64_t n = t.numel();
    switch (t.dtype()) {
        case DType::F32:
            std::memcpy(dst, t.data<float>(), static_cast<size_t>(n) * sizeof(float));
            break;
        case DType::BF16: {
            const uint16_t* src = t.data<uint16_t>();
            for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
            break;
        }
        case DType::F16: {
            const uint16_t* src = t.data<uint16_t>();
            for (int64_t i = 0; i < n; ++i) dst[i] = f16_to_f32(src[i]);
            break;
        }
        case DType::I8:
            throw std::invalid_argument("to_f32: I8 needs a scale to dequantize; not a plain conversion");
    }
    return out;
}

}  // namespace engine