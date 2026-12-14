#include "mmap_file.h"

#if !defined(__unix__) && !defined(__APPLE__)
#error "mmap_file.cpp needs a POSIX system (build under WSL/Linux)"
#endif

#include <cassert>
#include <cerrno>
#include <system_error>
#include <utility>

#include <fcntl.h>      // open
#include <sys/mman.h>   // mmap, munmap, madvise
#include <sys/stat.h>   // fstat
#include <unistd.h>     // close

namespace engine {

namespace {

// Throw an exception that carries both our message and the OS's reason
// (e.g. "No such file or directory").
[[noreturn]] void throw_os_error(const std::string& what) {
    throw std::system_error(errno, std::generic_category(), what);
}

// Closes a file descriptor when it goes out of scope (RAII for the fd).
struct FdGuard {
    int fd;
    ~FdGuard() {
        if (fd >= 0) ::close(fd);
    }
};

}  // namespace

MmapFile::MmapFile(const std::string& path, Mode mode) : path_(path), mode_(mode) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw_os_error("MmapFile: cannot open '" + path + "'");
    FdGuard guard{fd};  // closes fd on every exit path, including exceptions

    struct stat st {};
    if (::fstat(fd, &st) != 0) throw_os_error("MmapFile: cannot stat '" + path + "'");
    if (!S_ISREG(st.st_mode))
        throw std::system_error(EINVAL, std::generic_category(),
                                "MmapFile: '" + path + "' is not a regular file");

    size_ = static_cast<size_t>(st.st_size);
    if (size_ == 0) return;  // mmap of length 0 is an error; an empty file maps to nothing

    // ReadOnly:     PROT_READ, MAP_PRIVATE -> writes crash (guard against bugs).
    // CopyOnWrite:  PROT_READ|PROT_WRITE, MAP_PRIVATE -> writes go to private
    //               copies of the pages; the file on disk never changes.
    const int prot = (mode == Mode::CopyOnWrite) ? (PROT_READ | PROT_WRITE) : PROT_READ;
    void* p = ::mmap(nullptr, size_, prot, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
        size_ = 0;
        throw_os_error("MmapFile: cannot mmap '" + path + "'");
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