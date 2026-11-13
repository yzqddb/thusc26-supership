"""Cheaper process exit: page-locked host buffers that are quick to release (run inside runtime/, last of the patches).

The official timing ends when the process has exited. With the output closed the worker calls _exit(0) at once; what
remains is the kernel releasing the CUDA context, and the page-locked host buffers (about 42 MB) are a large part of
it: memory from cudaHostAlloc costs about 0.3 ms/MB when the process exits (0.15 ms/MB if freed explicitly), memory
of our own that is registered with cudaHostRegister costs about 0.02 ms/MB to unregister.
(Calling cudaDeviceReset or freeing every object before _exit is slower, not faster: the driver does the same work.)

Buffers of 2 MB or more are now anonymous 2 MB-aligned mappings (transparent huge pages where the kernel grants them)
registered with CUDA; smaller ones stay with cudaHostAlloc. Just before _exit the registered buffers are unregistered
(SS_EXIT_FREE=2 also frees the cudaHostAlloc ones, 0 releases nothing; SS_PIN_REGISTER=0 restores cudaHostAlloc for
everything). Nothing changes before the output file is closed."""
p = "supership_cuda_variable.cpp"
s = open(p).read()


def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


sub("#include <unistd.h>\n", r'''#include <unistd.h>
#include <sys/mman.h>
// --- page-locked host memory with a cheap release (patch_pinexit.py) ---
struct SSHostBlock { void* p; size_t bytes; void* raw; size_t mapped; };  // raw == nullptr: from cudaHostAlloc
static std::vector<SSHostBlock>& ss_host_blocks() { static std::vector<SSHostBlock> v; return v; }
static std::mutex& ss_host_mu() { static std::mutex m; return m; }
static cudaError_t ss_host_alloc(void** out, size_t bytes, unsigned flags) {
  static const bool reg = !std::getenv("SS_PIN_REGISTER") || std::string(std::getenv("SS_PIN_REGISTER")) != "0";
  const size_t huge = size_t(2) << 20;
  if (reg && bytes >= huge) {
    const size_t len = (bytes + huge - 1) / huge * huge, mapped = len + huge;
    void* raw = mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw != MAP_FAILED) {
      void* q = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(raw) + huge - 1) & ~uintptr_t(huge - 1));
      madvise(q, len, MADV_HUGEPAGE);
      std::memset(q, 0, len);
      if (cudaHostRegister(q, len, cudaHostRegisterDefault) == cudaSuccess) {
        std::lock_guard<std::mutex> l(ss_host_mu());
        ss_host_blocks().push_back({q, len, raw, mapped});
        *out = q;
        return cudaSuccess;
      }
      (void)cudaGetLastError();
      munmap(raw, mapped);
    }
  }
  cudaError_t e = cudaHostAlloc(out, bytes, flags);
  if (e == cudaSuccess) { std::lock_guard<std::mutex> l(ss_host_mu()); ss_host_blocks().push_back({*out, bytes, nullptr, 0}); }
  return e;
}
static cudaError_t ss_host_free(void* q) {
  SSHostBlock b{q, 0, nullptr, 0};
  {
    std::lock_guard<std::mutex> l(ss_host_mu());
    auto& v = ss_host_blocks();
    for (size_t i = 0; i < v.size(); ++i) if (v[i].p == q) { b = v[i]; v.erase(v.begin() + i); break; }
  }
  if (!b.raw) return cudaFreeHost(q);
  cudaError_t e = cudaHostUnregister(q);
  munmap(b.raw, b.mapped);
  return e;
}
// Called with the output closed, right before _exit: release what would otherwise be released, more slowly, by the
// kernel while the process exits.
static void ss_host_release_all() {
  const char* v = std::getenv("SS_EXIT_FREE");
  const int mode = v ? std::atoi(v) : 1;
  if (mode <= 0) return;
  cudaDeviceSynchronize();
  for (const SSHostBlock& b : ss_host_blocks()) {
    if (b.raw) cudaHostUnregister(b.p);
    else if (mode >= 2) cudaFreeHost(b.p);
  }
}
#define cudaHostAlloc ss_host_alloc
#define cudaFreeHost ss_host_free
''')
sub("std::fflush(stderr); std::fflush(stdout); _exit(0);", "std::fflush(stderr); std::fflush(stdout); ss_host_release_all(); _exit(0);")
sub("""    std::fflush(stderr); std::fflush(stdout);
    _exit(0);""", """    std::fflush(stderr); std::fflush(stdout);
    ss_host_release_all();
    _exit(0);""")
if "#include <mutex>" not in s:
    s = s.replace("#include <unistd.h>\n", "#include <unistd.h>\n#include <mutex>\n", 1)
if "#include <cstring>" not in s:
    s = s.replace("#include <unistd.h>\n", "#include <unistd.h>\n#include <cstring>\n", 1)
open(p, "w").write(s)
print("page-locked buffers registered from huge pages, released before _exit (SS_PIN_REGISTER / SS_EXIT_FREE)")
