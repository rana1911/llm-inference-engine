// test_thread_pool.cpp — tests for src/runtime/thread_pool.h (Day 19).
//
// A thread pool can look right and still be wrong in ways a single run won't show: an
// index done twice or never, a lost wake-up that hangs once in 10,000 calls, an
// exception that kills the process, a deadlock when called from inside itself. Each
// test below targets one of those. Run them under ThreadSanitizer too (see the end of
// this file) to catch data races.
//
// Run: ./build/test_thread_pool

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include "runtime/thread_pool.h"

using engine::ThreadPool;

namespace {
const int kThreadCounts[] = {1, 2, 3, 4, 8};
}

// ---- Construction ----------------------------------------------------------------------

TEST(ThreadPool, SizeAndBadThreadCounts) {
    for (int t : kThreadCounts) EXPECT_EQ(ThreadPool(t).size(), t);
    EXPECT_THROW(ThreadPool(0), std::invalid_argument);
    EXPECT_THROW(ThreadPool(-2), std::invalid_argument);
    EXPECT_GE(ThreadPool::hardware_threads(), 1);
}

TEST(ThreadPool, CreateAndDestroyManyTimes) {
    // The destructor must wake and join every worker, including ones that never ran a
    // job; a missed wake-up here hangs the test.
    for (int i = 0; i < 200; ++i) {
        ThreadPool pool(4);
        if (i % 2) pool.parallel_for(10, [](int64_t, int64_t) {});
    }
}

// ---- The split -------------------------------------------------------------------------

TEST(ThreadPool, EveryIndexExactlyOnce) {
    for (int t : kThreadCounts) {
        ThreadPool pool(t);
        for (int64_t n : {1, 2, 3, 7, 8, 100, 1000, 4097}) {
            std::vector<std::atomic<int>> hits(static_cast<size_t>(n));
            pool.parallel_for(n, [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) hits[static_cast<size_t>(i)]++;
            });
            for (int64_t i = 0; i < n; ++i)
                ASSERT_EQ(hits[static_cast<size_t>(i)].load(), 1)
                    << "index " << i << ", n " << n << ", threads " << t;
        }
    }
}

TEST(ThreadPool, ChunksAreContiguousDisjointAndAtMostOnePerThread) {
    ThreadPool pool(4);
    std::mutex m;
    std::vector<std::pair<int64_t, int64_t>> seen;
    pool.parallel_for(10, [&](int64_t b, int64_t e) {
        std::lock_guard<std::mutex> lock(m);
        seen.emplace_back(b, e);
    });
    std::sort(seen.begin(), seen.end());
    // 10 split 4 ways: [0,2) [2,5) [5,7) [7,10)
    EXPECT_EQ(seen, (std::vector<std::pair<int64_t, int64_t>>{{0, 2}, {2, 5}, {5, 7}, {7, 10}}));
}

TEST(ThreadPool, SplitIsTheSameEveryTime) {
    // Static split: chunk t is always [n*t/T, n*(t+1)/T). That is what makes parallel
    // results bit-identical run to run.
    for (int T : kThreadCounts)
        for (int64_t n : {1, 5, 768, 50257}) {
            int64_t covered = 0;
            for (int t = 0; t < T; ++t) {
                const auto [b, e] = ThreadPool::chunk(n, t, T);
                EXPECT_EQ(b, covered);
                EXPECT_LE(e - b, n / T + 1);  // balanced: sizes differ by at most 1
                covered = e;
            }
            EXPECT_EQ(covered, n);
        }
}

TEST(ThreadPool, EmptyRangeAndFewerItemsThanThreads) {
    ThreadPool pool(8);
    int calls = 0;
    pool.parallel_for(0, [&](int64_t, int64_t) { ++calls; });
    pool.parallel_for(-5, [&](int64_t, int64_t) { ++calls; });
    EXPECT_EQ(calls, 0);  // nothing to do: f is never called

    std::atomic<int> chunks{0}, items{0};
    pool.parallel_for(3, [&](int64_t b, int64_t e) {
        chunks++;
        items += static_cast<int>(e - b);
    });
    EXPECT_EQ(items.load(), 3);
    EXPECT_EQ(chunks.load(), 3);  // only non-empty chunks are run
}

// ---- Really parallel -------------------------------------------------------------------

TEST(ThreadPool, ChunksRunAtTheSameTimeOnDifferentThreads) {
    // Each chunk waits until all 4 have started. If the pool ran them one after another,
    // the first would wait forever, so the wait has a 5 s limit and the test fails.
    ThreadPool pool(4);
    std::atomic<int> arrived{0};
    std::atomic<bool> all_met{true};
    std::mutex m;
    std::set<std::thread::id> ids;
    pool.parallel_for(4, [&](int64_t, int64_t) {
        {
            std::lock_guard<std::mutex> lock(m);
            ids.insert(std::this_thread::get_id());
        }
        arrived++;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (arrived.load() < 4)
            if (std::chrono::steady_clock::now() > deadline) {
                all_met = false;
                break;
            }
    });
    EXPECT_TRUE(all_met.load()) << "the 4 chunks did not run concurrently";
    EXPECT_EQ(ids.size(), 4u);
}

TEST(ThreadPool, CallerRunsTheFirstChunk) {
    ThreadPool pool(4);
    const auto me = std::this_thread::get_id();
    std::thread::id first_chunk_thread;
    pool.parallel_for(8, [&](int64_t b, int64_t) {
        if (b == 0) first_chunk_thread = std::this_thread::get_id();
    });
    EXPECT_EQ(first_chunk_thread, me);

    ThreadPool one(1);  // no workers: everything runs on the caller
    std::thread::id where;
    one.parallel_for(100, [&](int64_t, int64_t) { where = std::this_thread::get_id(); });
    EXPECT_EQ(where, me);
}

// ---- Many calls, correctness of the results --------------------------------------------

TEST(ThreadPool, TenThousandCallsInARow) {
    // Stresses the sleep / wake-up protocol: a lost wake-up or a worker running a job
    // twice shows up as a hang or a wrong total.
    ThreadPool pool(4);
    std::atomic<int64_t> total{0};
    for (int call = 0; call < 10000; ++call)
        pool.parallel_for(17, [&](int64_t b, int64_t e) { total += e - b; });
    EXPECT_EQ(total.load(), 17 * 10000);
}

TEST(ThreadPool, ParallelResultEqualsSerialResultExactly) {
    // The way the model will use it: each thread writes its own part of the output.
    // Each output element is computed by one thread with the same arithmetic as the
    // serial loop, so the results must be bit-identical, not just close.
    const int64_t rows = 257, cols = 129;
    std::vector<float> a(rows * cols);
    for (size_t i = 0; i < a.size(); ++i) a[i] = std::sin(static_cast<float>(i) * 0.37f);
    auto row_sums = [&](std::vector<float>& out, int64_t b, int64_t e) {
        for (int64_t r = b; r < e; ++r) {
            float s = 0;
            for (int64_t c = 0; c < cols; ++c) s += a[r * cols + c] * 1.0001f;
            out[r] = s;
        }
    };
    std::vector<float> serial(rows);
    row_sums(serial, 0, rows);
    for (int t : kThreadCounts) {
        ThreadPool pool(t);
        std::vector<float> par(rows, -1.0f);
        pool.parallel_for(rows, [&](int64_t b, int64_t e) { row_sums(par, b, e); });
        EXPECT_EQ(par, serial) << t << " threads";
    }
}

// ---- Failure modes ----------------------------------------------------------------------

TEST(ThreadPool, ExceptionReachesTheCallerAndThePoolStillWorks) {
    ThreadPool pool(4);
    std::atomic<int> finished{0};
    try {
        pool.parallel_for(4, [&](int64_t b, int64_t) {
            if (b == 2) throw std::runtime_error("chunk 2 failed");
            finished++;
        });
        FAIL() << "expected the exception to be rethrown";
    } catch (const std::runtime_error& e) {
        EXPECT_STREQ(e.what(), "chunk 2 failed");
    }
    EXPECT_EQ(finished.load(), 3);  // the other chunks still ran to the end

    std::atomic<int> after{0};
    pool.parallel_for(100, [&](int64_t b, int64_t e) { after += static_cast<int>(e - b); });
    EXPECT_EQ(after.load(), 100);
}

TEST(ThreadPool, ExceptionInTheCallersOwnChunk) {
    ThreadPool pool(3);
    EXPECT_THROW(pool.parallel_for(3,
                                   [](int64_t b, int64_t) {
                                       if (b == 0) throw std::logic_error("first chunk");
                                   }),
                 std::logic_error);
    int64_t n = 0;
    std::mutex m;
    pool.parallel_for(9, [&](int64_t b, int64_t e) {
        std::lock_guard<std::mutex> lock(m);
        n += e - b;
    });
    EXPECT_EQ(n, 9);
}

TEST(ThreadPool, NestedCallRunsInlineInsteadOfDeadlocking) {
    // Inside a chunk, every worker is busy with the outer job; waiting for them would
    // never end. The inner parallel_for must run inline on the current thread.
    ThreadPool pool(4);
    std::atomic<int64_t> inner_items{0};
    pool.parallel_for(4, [&](int64_t, int64_t) {
        const auto me = std::this_thread::get_id();
        pool.parallel_for(10, [&](int64_t b, int64_t e) {
            EXPECT_EQ(std::this_thread::get_id(), me);
            inner_items += e - b;
        });
    });
    EXPECT_EQ(inner_items.load(), 40);
}

TEST(ThreadPool, CallsFromSeveralThreadsAtOnceTakeTurns) {
    ThreadPool pool(4);
    std::atomic<int64_t> total{0};
    std::vector<std::thread> callers;
    for (int c = 0; c < 3; ++c)
        callers.emplace_back([&] {
            for (int i = 0; i < 500; ++i)
                pool.parallel_for(11, [&](int64_t b, int64_t e) { total += e - b; });
        });
    for (std::thread& t : callers) t.join();
    EXPECT_EQ(total.load(), 3 * 500 * 11);
}

TEST(ThreadPool, ConstLambdaAndFunctionObject) {
    ThreadPool pool(2);
    std::atomic<int> n{0};
    const auto f = [&](int64_t b, int64_t e) { n += static_cast<int>(e - b); };
    pool.parallel_for(6, f);  // a const lvalue
    struct Counter {
        std::atomic<int>* n;
        void operator()(int64_t b, int64_t e) const { *n += static_cast<int>(e - b); }
    };
    pool.parallel_for(4, Counter{&n});  // a temporary function object
    EXPECT_EQ(n.load(), 10);
}

// To look for data races, build this test with ThreadSanitizer (it can't be combined with
// AddressSanitizer, so use a separate build folder):
//     cmake -B build-tsan -DENGINE_SANITIZE=OFF -DENGINE_TSAN=ON
//     cmake --build build-tsan --target test_thread_pool && ./build-tsan/test_thread_pool
// A race prints "WARNING: ThreadSanitizer: data race" with both stack traces.
