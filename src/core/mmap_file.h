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
//   * Lazy by default: pages load on first touch. Populate::Eager (Linux
//     MAP_POPULATE) pre-faults the whole file inside the constructor instead,
//     so the load cost is paid upfront rather than during the first inference.
//
// Linux/POSIX only (we build under WSL). Native Windows would need
// CreateFileMapping/MapViewOfFile instead.

#include <cstddef>
#include <span>
#include <string>
#include <type_traits>

namespace engine {

class MmapFile {
public:
    enum class Mode { ReadOnly, CopyOnWrite };
    enum class Populate { Lazy, Eager };

    MmapFile() = default;  // empty: maps nothing

    // Maps the whole file. Throws std::system_error (with the path and the OS
    // error message) if the file can't be opened, stat'ed or mapped, or is too
    // large for this platform's address space.
    explicit MmapFile(const std::string& path, Mode mode = Mode::ReadOnly,
                      Populate populate = Populate::Lazy);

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

    // Ask the OS to start reading the file in the background (asynchronous;
    // for a synchronous upfront load use Populate::Eager instead).
    void prefetch() const;

    // BEST-EFFORT hint for transparent huge pages. On Linux, THP applies mainly
    // to anonymous memory; for file-backed mappings it only takes effect on
    // kernels built with CONFIG_READ_ONLY_THP_FOR_FS, for read-only,
    // executable-style mappings. So the kernel may accept the advice (return
    // true) and still use no huge pages. The return value only means "advice
    // accepted", NOT "huge pages in use".
    // For a real huge-page benefit (latency experiment, Day 25), copy the
    // weights into an anonymous buffer and madvise(MADV_HUGEPAGE) that buffer;
    // check AnonHugePages in /proc/self/smaps to confirm.
    bool advise_huge_pages() const;

private:
    void release() noexcept;

    std::byte* data_ = nullptr;
    size_t size_ = 0;
    std::string path_;
    Mode mode_ = Mode::ReadOnly;
};

// Compile-time checks (fail the build, not a test, if someone breaks them):
//   * MmapFile is move-only: it owns a mapping (a copy would unmap it twice).
//   * Its moves are noexcept: std::vector, when it grows, prefers moves that can't throw
//     (Effective Modern C++, Item 14).
static_assert(!std::is_copy_constructible_v<MmapFile> && !std::is_copy_assignable_v<MmapFile>,
              "MmapFile must be move-only");
static_assert(std::is_nothrow_move_constructible_v<MmapFile> &&
                  std::is_nothrow_move_assignable_v<MmapFile>,
              "MmapFile moves must be noexcept");

}  // namespace engine