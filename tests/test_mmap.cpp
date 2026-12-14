#include "../src/core/mmap_file.h"
#include "../src/core/tensor.h"
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>
#include <dirent.h>
#include <sys/wait.h>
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

  // 7. A big file (64 MB) maps instantly and reads correctly at the end
  { std::ofstream f("/tmp/big.bin",std::ios::binary); std::vector<char> z(1<<20,'x'); for(int i=0;i<64;i++) f.write(z.data(),z.size()); f.put('E'); }
  MmapFile big("/tmp/big.bin"); CHECK(big.size()==(64u<<20)+1 && (char)big.data()[big.size()-1]=='E');

  printf(fails? "%d FAILURES\n" : "ALL TESTS PASSED\n", fails);
  return fails;
}