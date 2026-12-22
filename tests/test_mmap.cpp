#include "../src/core/mmap_file.h"
#include "../src/core/tensor.h"
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>
#include <dirent.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <unistd.h>
using namespace engine;
static int fails=0;
#define CHECK(c) do{ if(!(c)){ printf("FAIL line %d: %s\n",__LINE__,#c); fails++; } }while(0)
static int count_fds(){ int n=0; DIR* d=opendir("/proc/self/fd"); while(readdir(d)) n++; closedir(d); return n; }

int main(){
  // 1. Build a tiny safetensors-like file: [u64 header_len][JSON header][float data]
  const char* path="/tmp/test_weights.bin";
  std::string header = R"({"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}})";
  while(header.size()%8) header+=' ';            // safetensors pads header to 8 bytes
  uint64_t hlen=header.size();
  float w[6]={1,2,3,4,5,6};
  { std::ofstream f(path,std::ios::binary);
    f.write((char*)&hlen,8); f.write(header.data(),hlen); f.write((char*)w,sizeof w); }

  int fds_before=count_fds();
  {
    MmapFile m(path);
    CHECK(m.size()==8+hlen+24 && !m.empty() && m.path()==path && m.mode()==MmapFile::Mode::ReadOnly);
    CHECK(count_fds()==fds_before);              // fd was closed after mapping
    uint64_t got; std::memcpy(&got,m.data(),8);  // header length (little-endian)
    CHECK(got==hlen);
    std::string hdr((const char*)m.data()+8, got);
    CHECK(hdr.find("\"F32\"")!=std::string::npos);
    // Zero-copy tensor view into the mapping
    const std::byte* tensor_start = m.data()+8+hlen;
    Tensor t = Tensor::view_of(const_cast<std::byte*>(tensor_start), {2,3}, DType::F32);
    CHECK(t.at(0,0)==1.f && t.at(1,2)==6.f && !t.owns_data());
    CHECK((const void*)t.raw()==(const void*)tensor_start);  // same memory: no copy
    CHECK(m.bytes().size()==m.size());
    m.prefetch();                                 // must not crash
    (void)m.advise_huge_pages();                  // may return false; must not crash

    // 2. Move constructor / move assignment
    const std::byte* p=m.data();
    MmapFile m2=std::move(m);
    CHECK(m.data()==nullptr && m.size()==0 && m.empty());
    CHECK(m2.data()==p && m2.size()==8+hlen+24);
    MmapFile m3(path); m3=std::move(m2);         // old m3 mapping unmapped (ASan/leak check)
    CHECK(m3.data()==p && m2.data()==nullptr);
    MmapFile& r=m3; m3=std::move(r);              // self-move is safe
    CHECK(m3.data()==p);
  }
  CHECK(count_fds()==fds_before);

  // 3. Copy-on-write: we can modify memory, file on disk stays unchanged
  {
    MmapFile cow(path, MmapFile::Mode::CopyOnWrite);
    float* data=(float*)(cow.mutable_data()+8+hlen);
    data[0]=99.f; CHECK(data[0]==99.f);
  }
  { MmapFile again(path); float v; std::memcpy(&v,again.data()+8+hlen,4); CHECK(v==1.f); }

  // 4. Read-only mapping: writing must crash (SIGSEGV) — run in a child process
  pid_t pid=fork();
  if(pid==0){ MmapFile ro(path); volatile std::byte* q=const_cast<std::byte*>(ro.data()); q[0]=std::byte{1}; _exit(0); }
  int status; waitpid(pid,&status,0);
  // Plain build: killed by SIGSEGV/SIGBUS. Under ASan: ASan catches the SEGV and exits non-zero.
  CHECK(!(WIFEXITED(status) && WEXITSTATUS(status)==0));

  // 5. Errors: missing file, directory
  bool threw=false; std::string msg;
  try{ MmapFile bad("/tmp/does_not_exist.safetensors"); }catch(const std::system_error& e){ threw=true; msg=e.what(); }
  CHECK(threw && msg.find("does_not_exist")!=std::string::npos && msg.find("No such file")!=std::string::npos);
  printf("  error message example: %s\n", msg.c_str());
  threw=false; try{ MmapFile dir("/tmp"); }catch(const std::system_error&){ threw=true; }
  CHECK(threw);
  CHECK(count_fds()==fds_before);              // no fd leaked on error paths

  // 6. Empty file and default-constructed object
  { std::ofstream f("/tmp/empty.bin"); }
  MmapFile e("/tmp/empty.bin"); CHECK(e.empty() && e.data()==nullptr && e.bytes().empty());
  MmapFile d; CHECK(d.empty());

  { std::ofstream f("/tmp/big.bin",std::ios::binary); std::vector<char> z(1<<20,'x'); for(int i=0;i<64;i++) f.write(z.data(),z.size()); f.put('E'); }
  // 7b. Populate::Eager: every page is resident right after mapping (checked with mincore)
  {
    MmapFile eager("/tmp/big.bin", MmapFile::Mode::ReadOnly, MmapFile::Populate::Eager);
    long page = sysconf(_SC_PAGESIZE);
    size_t npages = (eager.size() + page - 1) / page;
    std::vector<unsigned char> resident(npages);
    CHECK(mincore((void*)eager.data(), eager.size(), resident.data()) == 0);
    size_t in_ram = 0; for (unsigned char r : resident) in_ram += (r & 1);
    printf("  Eager: %zu / %zu pages resident right after mmap\n", in_ram, npages);
    CHECK(in_ram == npages);
    CHECK((char)eager.data()[eager.size()-1] == 'E');
  }

  // 7. A big file (64 MB) maps instantly and reads correctly at the end
  { std::ofstream f("/tmp/big.bin",std::ios::binary); std::vector<char> z(1<<20,'x'); for(int i=0;i<64;i++) f.write(z.data(),z.size()); f.put('E'); }
  MmapFile big("/tmp/big.bin"); CHECK(big.size()==(64u<<20)+1 && (char)big.data()[big.size()-1]=='E');

  // 8. Tensor move semantics (Day 16). Every owning buffer in the engine is a Tensor, so
  //    its moves must hand the memory over exactly once. ASan reports a leak or a double
  //    free here if they don't.
  {
    // 8a. Move construction: the data pointer moves, the source becomes empty.
    Tensor a = Tensor::zeros({2,3}); a.at(1,2)=7.f;
    const float* p = a.data<float>();
    Tensor b(std::move(a));
    CHECK(b.data<float>()==p && b.owns_data() && b.at(1,2)==7.f && b.size(0)==2);
    CHECK(a.empty() && !a.owns_data() && a.ndim()==0 && a.numel()==0);   // moved-from: empty, safe

    // 8b. Move assignment frees the target's old buffer (ASan: no leak) and takes the new one.
    Tensor c = Tensor::zeros({100});
    c = std::move(b);
    CHECK(c.data<float>()==p && c.at(1,2)==7.f && b.empty());

    // 8c. Self-move leaves the tensor intact.
    Tensor& r = c; c = std::move(r);
    CHECK(c.data<float>()==p && c.at(1,2)==7.f);

    // 8d. A view made before the owner moves still points at valid memory: the heap
    //     buffer itself never moves, only the handle to it.
    Tensor v = c.view();
    Tensor d = std::move(c);
    CHECK(v.data<float>()==d.data<float>() && v.at(1,2)==7.f && !v.owns_data());

    // 8e. std::vector<Tensor> growing (reallocating) moves the Tensors, not their data:
    //     a pointer taken before the growth stays valid. Gpt2 relies on this for its
    //     F32 copies of half-precision weights (converted_).
    std::vector<Tensor> ts;
    ts.push_back(Tensor::zeros({4})); ts.back().at(3)=5.f;
    const float* first = ts[0].data<float>();
    for(int i=0;i<100;i++) ts.push_back(Tensor::zeros({4}));          // forces several reallocations
    CHECK(ts[0].data<float>()==first && first[3]==5.f);

    // 8f. Moving a view moves only the handle; it never takes ownership.
    Tensor w = std::move(v);
    CHECK(w.data<float>()==p && !w.owns_data() && v.empty());
  }

  printf(fails? "%d FAILURES\n" : "ALL TESTS PASSED\n", fails);
  return fails;
}