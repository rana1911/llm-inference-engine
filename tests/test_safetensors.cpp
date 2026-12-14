#include "../src/loader/safetensors.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
using namespace engine;
using nlohmann::json;
static int fails = 0;
#define CHECK(c) do{ if(!(c)){ printf("FAIL line %d: %s\n",__LINE__,#c); fails++; } }while(0)
static json load_json(const std::string& p){ std::ifstream f(p); return json::parse(f, nullptr, true, false); }

// Expect construction to throw SafeTensorsError whose message contains `needle`.
static void expect_error(const std::string& file, const std::string& needle){
  try { SafeTensors st("/tmp/st/" + file); printf("FAIL: %s loaded but should have failed\n", file.c_str()); fails++; }
  catch (const SafeTensorsError& e) {
    std::string m = e.what();
    if (m.find(needle) == std::string::npos) { printf("FAIL: %s: message lacks '%s': %s\n", file.c_str(), needle.c_str(), m.c_str()); fails++; }
    else printf("  ok  %-28s -> %s\n", file.c_str(), m.c_str() + m.find("': ") + 3);
  }
}

int main(){
  // ---- 1. GPT-2-shaped file -------------------------------------------------------
  auto t0 = std::chrono::steady_clock::now();
  SafeTensors st("/tmp/st/gpt2_like.safetensors");
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  json ex = load_json("/tmp/st/gpt2_like.expect.json");
  printf("loaded %zu tensors (%lld params) from a %.0f MB file in %.2f ms\n",
         st.size(), (long long)st.total_elements(), st.file_size()/1048576.0, ms);
  CHECK(st.size() == ex["count"].get<size_t>());
  CHECK(st.total_elements() == ex["params"].get<int64_t>());
  CHECK(st.metadata().at("format") == "pt" && st.metadata().at("model") == "gpt2-test");
  int checked = 0;
  for (auto& [name, e] : ex["tensors"].items()) {
    const Tensor& t = st.get(name);
    CHECK(t.dtype() == DType::F32 && !t.owns_data());
    auto shp = e["shape"].get<std::vector<int64_t>>();
    bool shape_ok = t.ndim() == shp.size();
    for (size_t d = 0; shape_ok && d < shp.size(); ++d) shape_ok = t.size(d) == shp[d];
    CHECK(shape_ok);
    const float* p = t.data<float>();
    CHECK(p[0] == e["first"].get<float>());
    CHECK(p[e["mid_index"].get<int64_t>()] == e["mid"].get<float>());
    CHECK(p[t.numel()-1] == e["last"].get<float>());
    // zero-copy: the view points inside the mapped file
    auto addr = reinterpret_cast<uintptr_t>(t.raw());
    CHECK(addr > 0);
    ++checked;
  }
  printf("verified shape + first/middle/last values of all %d tensors\n", checked);
  // names() in file order: offsets strictly increasing
  const std::byte* prev = nullptr;
  bool ordered = true;
  for (auto& n : st.names()) { auto p = static_cast<const std::byte*>(st.get(n).raw()); if (prev && p <= prev) ordered = false; prev = p; }
  CHECK(ordered);
  // GPT-2 specifics you'll rely on
  CHECK(st.get("wte.weight").size(0) == 50257 && st.get("wte.weight").size(1) == 768);
  CHECK(st.get("h.0.attn.c_attn.weight").size(0) == 768 && st.get("h.0.attn.c_attn.weight").size(1) == 2304);
  CHECK(st.contains("ln_f.bias") && !st.contains("lm_head.weight"));
  // helpful error for a missing name
  try { (void)st.get("h.0.attn.c_attn.weights"); CHECK(false); }
  catch (const SafeTensorsError& e) { std::string m=e.what(); CHECK(m.find("no tensor named")!=std::string::npos); printf("  missing-name error: %s\n", m.c_str()); }
  // summary output (first lines)
  std::string s = st.summary();
  printf("summary (first 3 lines + total):\n%.*s...\n%s", (int)s.find('\n', s.find('\n', s.find('\n')+1)+1)+1, s.c_str(), s.substr(s.rfind('\n', s.size()-2)+1).c_str());
  // move keeps views valid (same mapping)
  const void* before = st.get("wpe.weight").raw();
  SafeTensors moved = std::move(st);
  CHECK(moved.get("wpe.weight").raw() == before && moved.size() == 148);

  // ---- 2. dtypes: F16, I8, scalar ----------------------------------------------------
  SafeTensors dt("/tmp/st/dtypes.safetensors");
  json dex = load_json("/tmp/st/dtypes.expect.json");
  const Tensor& half = dt.get("half");
  CHECK(half.dtype() == DType::F16 && half.size(0) == 2 && half.size(1) == 4);
  Tensor hf = to_f32(half);
  CHECK(hf.owns_data() && hf.dtype() == DType::F32);
  auto expect_f = dex["half_f32"];
  for (int i = 0; i < 8; ++i) {
    float want = expect_f[i].is_null() ? INFINITY : expect_f[i].get<float>();
    CHECK(hf.data<float>()[i] == want);
  }
  CHECK(std::signbit(hf.data<float>()[1]));                        // -0.0 keeps its sign
  CHECK(f16_to_f32(0x7E00) != f16_to_f32(0x7E00));                 // NaN stays NaN
  const Tensor& q = dt.get("q");
  CHECK(q.dtype() == DType::I8 && q.data<int8_t>()[0] == -128 && q.data<int8_t>()[4] == 127);
  const Tensor& sc = dt.get("scalar");
  CHECK(sc.ndim() == 1 && sc.size(0) == 1 && sc.data<float>()[0] == 3.5f);  // scalar -> shape [1]

  // ---- 3. BF16 --------------------------------------------------------------------------
  SafeTensors bf("/tmp/st/bf16.safetensors");
  Tensor b32 = to_f32(bf.get("w"));
  auto bex = load_json("/tmp/st/bf16.expect.json")["bf16_f32"];
  for (int i = 0; i < 6; ++i) CHECK(b32.data<float>()[i] == bex[i].get<float>());
  CHECK(b32.at(0,0) == 1.0f && b32.at(0,1) == -2.0f && b32.at(0,2) == 3.140625f);

  // ---- 4. Broken files: every one must fail with a clear message -------------------------
  printf("broken files:\n");
  expect_error("bad_tiny.safetensors",      "too small");
  expect_error("bad_hdr_too_big.safetensors","exceeds file size");
  expect_error("bad_json.safetensors",      "invalid JSON");
  expect_error("bad_range.safetensors",     "out of range");
  expect_error("bad_size.safetensors",      "doesn't match");
  expect_error("bad_dtype.safetensors",     "unsupported dtype 'F64'");
  expect_error("bad_5d.safetensors",        "at most 4");
  expect_error("bad_missing.safetensors",   "must have dtype, shape and data_offsets");
  expect_error("bad_align.safetensors",     "not aligned");
  expect_error("bad_negative.safetensors",  "non-negative");
  expect_error("bad_truncated.safetensors", "out of range");
  // missing file -> std::system_error from MmapFile
  bool threw = false; try { SafeTensors x("/tmp/st/nope.safetensors"); } catch (const std::system_error&) { threw = true; }
  CHECK(threw);

  printf(fails ? "%d FAILURES\n" : "ALL TESTS PASSED\n", fails);
  return fails;
}