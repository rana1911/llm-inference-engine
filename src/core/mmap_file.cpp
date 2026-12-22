#include "mmap_file.h"

#if !defined(__unix__) && !defined(__APPLE__)
#error "mmap_file.cpp needs a POSIX system (build under WSL/Linux)"
#endif

#include <cassert>
#include <cerrno>
#include <cstdint>
#include <system_error>
#include <type_traits>
#include <utility>

#include <fcntl.h>      // open
#include <sys/mman.h>   // mmap, munmap, madvise
#include <sys/stat.h>   // fstat
#include <unistd.h>     // close

namespace engine {

namespace {

// Throw an exception that carries both our message and the OS's reason
// (e.g. "No such file or directory"). The caller passes errno captured right
// after the failing call: building the message string allocates memory, and
// library calls are allowed to change errno even when they succeed.
[[noreturn]] void throw_os_error(int err, const std::string& what) {
    throw std::system_error(err, std::generic_category(), what);
}

// Closes a file descriptor when it goes out of scope (RAII for the fd).
// Non-copyable: a copy would close the same fd twice.
struct FdGuard {
    int fd;
    explicit FdGuard(int f) : fd(f) {}
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
    ~FdGuard() {
        if (fd >= 0) ::close(fd);
    }
};

static_assert(!std::is_copy_constructible_v<FdGuard> && !std::is_copy_assignable_v<FdGuard>,
              "FdGuard must not be copyable (double close)");

}  // namespace

MmapFile::MmapFile(const std::string& path, Mode mode, Populate populate)
    : path_(path), mode_(mode) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        const int err = errno;
        throw_os_error(err, "MmapFile: cannot open '" + path + "'");
    }
    FdGuard guard{fd};  // closes fd on every exit path, including exceptions

    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        throw_os_error(err, "MmapFile: cannot stat '" + path + "'");
    }
    if (!S_ISREG(st.st_mode))
        throw std::system_error(EINVAL, std::generic_category(),
                                "MmapFile: '" + path + "' is not a regular file");

    // st_size is off_t (64-bit with large-file support); size_t may be 32-bit
    // on 32-bit targets. Refuse rather than silently truncate a >4 GB file.
    if (st.st_size < 0 ||
        static_cast<std::uintmax_t>(st.st_size) > static_cast<std::uintmax_t>(SIZE_MAX))
        throw std::system_error(EFBIG, std::generic_category(),
                                "MmapFile: '" + path + "' is too large to map on this platform");
    size_ = static_cast<size_t>(st.st_size);
    if (size_ == 0) return;  // mmap of length 0 is an error; an empty file maps to nothing

    // ReadOnly:     PROT_READ, MAP_PRIVATE -> writes crash (guard against bugs).
    // CopyOnWrite:  PROT_READ|PROT_WRITE, MAP_PRIVATE -> writes go to private
    //               copies of the pages; the file on disk never changes.
    const int prot = (mode == Mode::CopyOnWrite) ? (PROT_READ | PROT_WRITE) : PROT_READ;
    int flags = MAP_PRIVATE;
#ifdef MAP_POPULATE
    if (populate == Populate::Eager) flags |= MAP_POPULATE;  // pre-fault all pages now (Linux)
#else
    (void)populate;  // not available on this platform: fall back to lazy loading
#endif
    void* p = ::mmap(nullptr, size_, prot, flags, fd, 0);
    if (p == MAP_FAILED) {
        const int err = errno;
        size_ = 0;
        throw_os_error(err, "MmapFile: cannot mmap '" + path + "'");
    }
    data_ = static_cast<std::byte*>(p);
    // The fd can be closed now: the mapping keeps the file contents alive.
}

MmapFile::~MmapFile() { release(); }

MmapFile::MmapFile(MmapFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      path_(std::move(other.path_)),
      mode_(other.mode_) {}

MmapFile& MmapFile::operator=(MmapFile&& other) noexcept {
    if (this != &other) {
        release();  // unmap whatever we held before
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
        path_ = std::move(other.path_);
        mode_ = other.mode_;
    }
    return *this;
}

void MmapFile::release() noexcept {
    if (data_ != nullptr) {
        ::munmap(data_, size_);  // can only fail on invalid arguments; nothing useful to do
        data_ = nullptr;
        size_ = 0;
    }
}

std::byte* MmapFile::mutable_data() {
    assert(mode_ == Mode::CopyOnWrite && "mutable_data() needs Mode::CopyOnWrite");
    return data_;
}

void MmapFile::prefetch() const {
    if (data_ != nullptr) ::madvise(data_, size_, MADV_WILLNEED);
}

bool MmapFile::advise_huge_pages() const {
#ifdef MADV_HUGEPAGE
    if (data_ == nullptr) return false;
    return ::madvise(data_, size_, MADV_HUGEPAGE) == 0;
#else
    return false;
#endif
}

}  // namespace engine