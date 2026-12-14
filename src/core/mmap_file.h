#pragma once
// mmap_file.h — memory-map a file (e.g. model.safetensors) into the process.
//
// Why mmap instead of reading the file?
//   * No copy: the OS maps the file's pages straight into our address space.
//     Weight tensors become views (Tensor::view_of) pointing into this memory.
//   * Fast startup: nothing is read until a page is first touched; the OS
//     loads pages on demand and can drop/reload them under memory pressure.
//   * The OS page cache is shared: running the engine twice doesn't double RAM.
//
// Design (same style as tensor.h):
//   * RAII: the constructor maps, the destructor unmaps. You can't forget.
//   * Move-only: two objects unmapping the same region would be a bug.
//   * Read-only by default. Writing to a read-only mapping crashes (SIGSEGV),
//     which is a useful guard against accidentally modifying weights.
//     CopyOnWrite mode lets you modify pages in memory (e.g. in-place
//     conversions) without ever changing the file on disk.
//
// Linux/POSIX only (we build under WSL). Native Windows would need
// CreateFileMapping/MapViewOfFile instead.

#include <cstddef>
#include <span>
#include <string>

namespace engine {

class MmapFile {
public:
    enum class Mode { ReadOnly, CopyOnWrite };

    MmapFile() = default;  // empty: maps nothing

    // Maps the whole file. Throws std::system_error (with the path and the OS
    // error message) if the file can't be opened, stat'ed or mapped.
    explicit MmapFile(const std::string& path, Mode mode = Mode::ReadOnly);

    ~MmapFile();

    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;
    MmapFile(MmapFile&& other) noexcept;
    MmapFile& operator=(MmapFile&& other) noexcept;

    // ---- Access -------------------------------------------------------------

    const std::byte* data() const { return data_; }
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    std::span<const std::byte> bytes() const { return {data_, size_}; }

    // Writable pointer: only allowed in CopyOnWrite mode (asserts otherwise).
    std::byte* mutable_data();

    const std::string& path() const { return path_; }
    Mode mode() const { return mode_; }

    // ---- Hints to the OS (optional; safe to ignore failures) ------------------

    // Read the file in from disk in the background now (faster first token).
    void prefetch() const;

    // Ask for transparent huge pages to cut TLB misses (latency experiment, Day 25).
    // Only has an effect on CopyOnWrite/anonymous memory on most kernels;
    // returns false if the kernel refused.
    bool advise_huge_pages() const;

private:
    void release() noexcept;

    std::byte* data_ = nullptr;
    size_t size_ = 0;
    std::string path_;
    Mode mode_ = Mode::ReadOnly;
};

}  // namespace engine