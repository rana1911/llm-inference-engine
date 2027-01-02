cmake_minimum_required(VERSION 3.20)
project(llm_engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

# Debug builds: catch memory errors and undefined behavior immediately.
option(ENGINE_SANITIZE "Build with AddressSanitizer + UBSan" ON)
if(ENGINE_SANITIZE AND CMAKE_BUILD_TYPE STREQUAL "Debug")
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

# ThreadSanitizer finds data races between threads (Day 19). It can't be combined with
# AddressSanitizer, so it is a separate, opt-in build:
#   cmake -B build-tsan -DENGINE_SANITIZE=OFF -DENGINE_TSAN=ON
option(ENGINE_TSAN "Build with ThreadSanitizer (use with -DENGINE_SANITIZE=OFF)" OFF)
if(ENGINE_TSAN)
  if(ENGINE_SANITIZE AND CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(FATAL_ERROR "ENGINE_TSAN needs -DENGINE_SANITIZE=OFF (TSan and ASan can't be combined)")
  endif()
  add_compile_options(-fsanitize=thread -g -O1)
  add_link_options(-fsanitize=thread)
endif()

# nlohmann/json (header-only), downloaded at configure time.
include(FetchContent)
FetchContent_Declare(json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(json)

# Core library
add_library(engine
  src/core/mmap_file.cpp
  src/loader/safetensors.cpp
  src/model/gpt2.cpp
  src/tokenizer/bpe.cpp
  src/generate/sampler.cpp
  src/generate/generator.cpp
  src/runtime/thread_pool.cpp
  src/ops/matmul_avx2.cpp
  src/ops/matmul_int8.cpp
  src/quant/quantize.cpp)
target_include_directories(engine PUBLIC src)
# Only the AVX2 kernels get AVX2 and FMA (Day 24); everything else keeps plain float math.
set_source_files_properties(src/ops/matmul_avx2.cpp src/ops/matmul_int8.cpp
                            PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
find_package(Threads REQUIRED)  # std::thread (the thread pool)
target_link_libraries(engine PUBLIC nlohmann_json::nlohmann_json Threads::Threads)

# The command-line program: ./build/llm --prompt "Hello, my name is"
add_executable(llm src/main.cpp)
target_link_libraries(llm PRIVATE engine)

# Tools
add_executable(inspect_weights tools/inspect_weights.cpp)
target_link_libraries(inspect_weights PRIVATE engine)

# Tests (run: python3 tests/make_safetensors_fixtures.py first, then ctest)
enable_testing()
add_executable(test_mmap tests/test_mmap.cpp)
target_link_libraries(test_mmap PRIVATE engine)
add_test(NAME mmap COMMAND test_mmap)
add_executable(test_safetensors tests/test_safetensors.cpp)
target_link_libraries(test_safetensors PRIVATE engine)
add_test(NAME safetensors COMMAND test_safetensors)

# GoogleTest, downloaded at configure time (used by the tests from Day 6 on).
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/releases/download/v1.15.2/googletest-1.15.2.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# Ops tests. The PyTorch comparisons need: python tools/dump_reference.py
# (they read models/gpt2/ by default, or $ENGINE_GPT2_DIR, and skip if it's missing).
add_executable(test_ops tests/test_ops.cpp)
target_link_libraries(test_ops PRIVATE engine GTest::gtest_main)
target_compile_definitions(test_ops PRIVATE ENGINE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME ops COMMAND test_ops)

# GPT-2 model tests (Day 9). The PyTorch comparisons need the same files as test_ops.
add_executable(test_gpt2 tests/test_gpt2.cpp)
target_link_libraries(test_gpt2 PRIVATE engine GTest::gtest_main)
target_compile_definitions(test_gpt2 PRIVATE ENGINE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME gpt2 COMMAND test_gpt2)

# Save our logits for a hand comparison with PyTorch (tools/compare_logits.py).
add_executable(dump_logits tools/dump_logits.cpp)
target_link_libraries(dump_logits PRIVATE engine)

# Tokenizer tests (Days 10-11). The GPT-2 vocabulary tests need vocab.json, merges.txt
# and tokenizer_reference.json (python tools/dump_tokenizer_reference.py models/gpt2).
add_executable(test_quantize tests/test_quantize.cpp)
target_link_libraries(test_quantize PRIVATE engine GTest::gtest_main)
target_compile_definitions(test_quantize PRIVATE ENGINE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME quantize COMMAND test_quantize)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE engine GTest::gtest_main)
target_compile_definitions(test_tokenizer PRIVATE ENGINE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME tokenizer COMMAND test_tokenizer)

# Sampler + generation loop tests (Day 12). The Hugging Face comparison needs
# reference.safetensors with "greedy_ids" (python tools/dump_reference.py).
add_executable(test_generate tests/test_generate.cpp)
target_link_libraries(test_generate PRIVATE engine GTest::gtest_main)
target_compile_definitions(test_generate PRIVATE ENGINE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME generate COMMAND test_generate)

# Thread pool (Day 19): split, concurrency, exceptions, nesting, many calls.
add_executable(test_thread_pool tests/test_thread_pool.cpp)
target_link_libraries(test_thread_pool PRIVATE engine GTest::gtest_main)
add_test(NAME thread_pool COMMAND test_thread_pool)
# A threading bug often shows up as a hang, not a failure: give up after 2 minutes.
set_tests_properties(thread_pool PROPERTIES TIMEOUT 120)

# Day 18: zero heap allocations per generated token. This program replaces the global
# operator new/delete with counting versions, so it must stay a separate executable.
add_executable(test_no_alloc tests/test_no_alloc.cpp)
target_link_libraries(test_no_alloc PRIVATE engine GTest::gtest_main)
target_compile_definitions(test_no_alloc PRIVATE ENGINE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME no_alloc COMMAND test_no_alloc)

# Benchmarks (Day 15). Not part of ctest: run them by hand, in a Release build only:
#   cmake -B build-release -DCMAKE_BUILD_TYPE=Release -DENGINE_SANITIZE=OFF
#   cmake --build build-release --target bench_ops bench_generate -j
# Google Benchmark, downloaded at configure time (its own tests switched off).
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(benchmark
  URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(benchmark)

# Microbenchmarks of every op at GPT-2 shapes.
add_executable(bench_ops bench/bench_ops.cpp bench/peak_fma.cpp)
set_source_files_properties(bench/peak_fma.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
target_link_libraries(bench_ops PRIVATE engine benchmark::benchmark)

# Day 25: decode-step weight reads with and without 2 MB pages.
add_executable(hugepages experiments/hugepages.cpp)
target_link_libraries(hugepages PRIVATE engine)

# End to end: prefill time and tokens/s at several context lengths.
add_executable(bench_generate bench/bench_generate.cpp)
target_link_libraries(bench_generate PRIVATE engine)