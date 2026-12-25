#pragma once
// thread_pool.h — a small fixed-size thread pool for data-parallel loops (Day 19).
//
// The only operation is parallel_for: split the range [0, n) into one contiguous chunk
// per thread, run f(begin, end) on every chunk at the same time, and return when all of
// them are done.
//
//     ThreadPool pool(4);                          // 4 threads: the caller + 3 workers
//     pool.parallel_for(rows, [&](int64_t begin, int64_t end) {
//         for (int64_t r = begin; r < end; ++r) compute_row(r);
//     });
//
// Design choices, each for a reason:
//   * Threads are created once and sleep between calls (on a condition variable).
//     Creating a std::thread per call would cost tens of microseconds each time;
//     the model calls parallel_for about 60 times per token from Day 20 on.
//   * The calling thread does chunk 0 itself instead of waiting idle, so
//     ThreadPool(1) has no workers at all and runs everything inline.
//   * Static split: thread t always gets [n*t/T, n*(t+1)/T). The same n gives the same
//     chunks every time, so each output is computed by the same arithmetic in the same
//     order: results are bit-identical to a serial loop (and run to run).
//   * No heap allocation per call: the task is passed as a plain pointer to the
//     caller's lambda plus a function pointer, not as a std::function (which may
//     allocate when the lambda captures more than a few pointers). This keeps the
//     zero-allocations-per-token guarantee (tests/test_no_alloc.cpp).
//   * An exception thrown by a chunk is caught, the other chunks still finish, and the
//     first exception is rethrown to the caller. The pool stays usable.
//   * Safe to misuse: a parallel_for called from inside a chunk runs inline (no
//     deadlock), and calls from several outside threads at once take turns.

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace engine {

class ThreadPool {
public:
    // n_threads = total threads doing work, including the caller (>= 1).
    explicit ThreadPool(int n_threads);
    ~ThreadPool();  // wakes and joins every worker

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;  // workers hold `this`: the pool must not move
    ThreadPool& operator=(ThreadPool&&) = delete;

    int size() const { return n_threads_; }

    // std::thread::hardware_concurrency(), or 1 if the system doesn't say.
    static int hardware_threads();

    // Run f(begin, end) for the chunks of [0, n), in parallel, and wait for all of them.
    // f is called at most size() times, only for non-empty chunks, each from a
    // different thread; chunks are disjoint and together cover [0, n).
    template <class F>
    void parallel_for(int64_t n, F&& f) {
        using Fn = std::remove_reference_t<F>;
        run(n, [](void* ctx, int64_t b, int64_t e) { (*static_cast<Fn*>(ctx))(b, e); },
            const_cast<void*>(static_cast<const void*>(&f)));
    }

    // The chunk thread t of T gets for a range of n (exposed for tests and callers that
    // want to know the split).
    static std::pair<int64_t, int64_t> chunk(int64_t n, int t, int T) {
        return {n * t / T, n * (t + 1) / T};
    }

private:
    using Call = void (*)(void* ctx, int64_t begin, int64_t end);

    void run(int64_t n, Call call, void* ctx);
    void worker_loop(int index);
    void run_chunk(int index) noexcept;  // runs chunk `index` of the current job

    const int n_threads_;
    std::vector<std::thread> workers_;  // n_threads_ - 1 of them

    std::mutex call_mutex_;  // one parallel_for at a time (callers from outside take turns)

    std::mutex m_;                  // guards everything below
    std::condition_variable start_; // workers wait here for a new job
    std::condition_variable done_;  // the caller waits here for the workers to finish
    uint64_t generation_ = 0;       // +1 per job; a worker runs each generation once
    bool stop_ = false;
    int pending_ = 0;               // workers still running the current job

    // The current job (written by the caller before generation_ changes).
    int64_t n_ = 0;
    Call call_ = nullptr;
    void* ctx_ = nullptr;
    std::exception_ptr error_;      // first exception thrown by any chunk
};

// Compile-time check: a pool owns threads that point back at it, so it can't be copied
// or moved (moving would leave the workers with a dangling pointer).
static_assert(!std::is_copy_constructible_v<ThreadPool> &&
                  !std::is_move_constructible_v<ThreadPool>,
              "ThreadPool must be neither copyable nor movable");

}  // namespace engine
