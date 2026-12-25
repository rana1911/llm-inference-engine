// thread_pool.cpp — see thread_pool.h for the design.
//
// One job, step by step (T threads = the caller + T-1 workers):
//
//   caller                                   each worker i (1..T-1)
//   ------                                   ----------------------
//   lock m_; store n, call, ctx;             sleeping in start_.wait(...)
//   pending_ = T-1; ++generation_;
//   unlock; start_.notify_all()       --->   wakes: generation_ changed
//   run chunk 0 itself                       run chunk i
//                                            lock m_; --pending_;
//   done_.wait(pending_ == 0)        <---    if it hit 0: done_.notify_one()
//   rethrow the first exception, if any      back to sleep
//
// The generation counter (instead of a "work ready" flag) means a worker can never run
// the same job twice or miss one: it remembers the last generation it ran and only
// wakes for a newer one.

#include "runtime/thread_pool.h"

#include <stdexcept>
#include <string>

namespace engine {

namespace {
// True while this thread is running a chunk; a parallel_for called then runs inline.
thread_local bool t_inside_pool_task = false;

struct InsideTask {
    bool previous;
    InsideTask() : previous(t_inside_pool_task) { t_inside_pool_task = true; }
    ~InsideTask() { t_inside_pool_task = previous; }
};
}  // namespace

ThreadPool::ThreadPool(int n_threads) : n_threads_(n_threads) {
    if (n_threads < 1)
        throw std::invalid_argument("ThreadPool: need at least 1 thread, got " +
                                    std::to_string(n_threads));
    workers_.reserve(static_cast<size_t>(n_threads - 1));
    try {
        for (int i = 1; i < n_threads; ++i) workers_.emplace_back([this, i] { worker_loop(i); });
    } catch (...) {  // could not start a thread: stop the ones already running
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        start_.notify_all();
        for (std::thread& w : workers_) w.join();
        throw;
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(m_);
        stop_ = true;
    }
    start_.notify_all();
    for (std::thread& w : workers_) w.join();
}

int ThreadPool::hardware_threads() {
    const unsigned n = std::thread::hardware_concurrency();
    return n == 0 ? 1 : static_cast<int>(n);
}

void ThreadPool::run_chunk(int index) noexcept {
    const auto [begin, end] = chunk(n_, index, n_threads_);
    if (begin >= end) return;  // more threads than items: nothing to do
    InsideTask inside;
    try {
        call_(ctx_, begin, end);
    } catch (...) {
        std::lock_guard<std::mutex> lock(m_);
        if (!error_) error_ = std::current_exception();
    }
}

void ThreadPool::run(int64_t n, Call call, void* ctx) {
    if (n <= 0) return;

    // Inline cases: one thread, or called from inside a chunk (a nested parallel_for
    // would otherwise wait for workers that are busy running the outer job: deadlock).
    if (n_threads_ == 1 || t_inside_pool_task) {
        InsideTask inside;
        call(ctx, 0, n);
        return;
    }

    std::lock_guard<std::mutex> one_at_a_time(call_mutex_);
    {
        std::lock_guard<std::mutex> lock(m_);
        n_ = n;
        call_ = call;
        ctx_ = ctx;
        error_ = nullptr;
        pending_ = n_threads_ - 1;
        ++generation_;
    }
    start_.notify_all();

    run_chunk(0);  // the caller does its share instead of waiting idle

    std::exception_ptr error;
    {
        std::unique_lock<std::mutex> lock(m_);
        done_.wait(lock, [this] { return pending_ == 0; });
        error = std::exchange(error_, nullptr);
        call_ = nullptr;
        ctx_ = nullptr;
    }
    if (error) std::rethrow_exception(error);
}

void ThreadPool::worker_loop(int index) {
    uint64_t seen = 0;  // the last generation this worker ran
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(m_);
            start_.wait(lock, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
        }
        // The job fields were written before generation_ changed, under m_, and are not
        // touched again until every worker has reported done: safe to read unlocked.
        run_chunk(index);
        bool last = false;
        {
            std::lock_guard<std::mutex> lock(m_);
            last = (--pending_ == 0);
        }
        if (last) done_.notify_one();
    }
}

}  // namespace engine
