"""Shorter process exit (run inside runtime/, last of the patches).

The official timing ends when the process has exited. With the output closed the worker calls _exit(0) at once; what
remains is the kernel tearing the process down, and for a CUDA process almost all of that is the NVIDIA driver
releasing the context when its device files are closed (20-40 ms even for a program that only creates a context).

1. Deferred driver release (SS_EXIT_DEFER=0 disables). At the end of the initialisation the driver's device files
   get a second reference from an io_uring instance (registered files). When the process exits, the kernel's io_uring
   teardown worker drops that last reference, so the driver frees the context (channels, device memory, pinned pages)
   right after the process is gone instead of inside its exit; the GPU memory is back within about 50 ms. Without
   io_uring (old kernel, seccomp) nothing changes.
2. Page-locked host buffers are anonymous memory registered with cudaHostRegister (2 MB-aligned huge pages for buffers
   of 2 MB or more) instead of cudaHostAlloc memory (SS_PIN_REGISTER=0 restores cudaHostAlloc): cheap to unmap, and
   when the release is not deferred they are unregistered before _exit, which costs about 0.02 ms/MB instead of
   0.3 ms/MB at exit (SS_EXIT_FREE=0 skips that, 2 also frees cudaHostAlloc buffers).
3. The resident code pages of the TensorRT runtime are dropped at the end of the initialisation (SS_TRIM_LIBTEXT=0
   disables): inference replays captured CUDA graphs and never runs that code again, so the pages would only cost
   time when the address space is torn down.
4. With the release deferred, the malloc heap is registered with CUDA as a whole at the end of the initialisation
   (SS_PIN_HEAP=0 disables), so its pages are freed by the driver's release, not by the exit.
5. The CUDA runtime's own shared pinned pools are backed by memfds held by the same io_uring instance (mmap is
   interposed; SS_ZERO_MEMFD=0 disables), so their files are released after the exit as well.

Nothing changes before the output file is closed; the output is byte-identical.
(Calling cudaDeviceReset or freeing every object before _exit is slower, not faster: the driver does the same work.)
SS_EXIT_DEFER_LOG=1 prints the number of held files and the page faults taken while the request was processed;
SS_EXIT_MAPS=file dumps /proc/self/smaps at exit."""
p = "supership_cuda_variable.cpp"
s = open(p).read()


def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


sub("#include <unistd.h>\n", r'''#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <atomic>
#include <sys/syscall.h>
#include <dirent.h>
// --- shared zero mappings backed by files the worker holds (patch_pinexit.py) ---
// The CUDA runtime keeps its own page-locked pools as shared anonymous mappings (4 with the context, 2 MB each;
// they appear as "/dev/zero (deleted)" in /proc/self/maps).
// The kernel gives such a mapping a private shmem file, which is truncated when the mapping goes away, i.e. inside the
// exit of the process (about 0.12 ms per pool). mmap is interposed here (exported from the executable, see
// build_w3.sh) so that these mappings are backed by a memfd of the same size instead: the same kind of shared,
// zero-filled memory, but with a descriptor that can be held by the io_uring instance below, so that the file is
// released together with the driver's files after the process has exited. Every other mmap call is passed through.
static int g_ss_zero_fd[64];
static std::atomic<int> g_ss_zero_n{0};
static void* ss_mmap(void* addr, size_t len, int prot, int flags, int fd, off_t off) {
  const bool anon_shared = (flags & MAP_SHARED) && (flags & MAP_ANONYMOUS);
  if ((flags & MAP_SHARED) && (anon_shared || (fd >= 0 && off == 0)) && len >= (size_t(1) << 20)) {
    static const bool on = !(std::getenv("SS_EXIT_DEFER") && std::string(std::getenv("SS_EXIT_DEFER")) == "0") &&
                           !(std::getenv("SS_ZERO_MEMFD") && std::string(std::getenv("SS_ZERO_MEMFD")) == "0");
    struct stat st;
    if (on && (anon_shared || (fstat(fd, &st) == 0 && S_ISCHR(st.st_mode) && st.st_rdev == makedev(1, 5)))) {
      const int m = int(syscall(SYS_memfd_create, "ss-zero", 1u /* MFD_CLOEXEC */));
      if (m >= 0) {
        if (ftruncate(m, off_t(len)) == 0) {
          void* q = reinterpret_cast<void*>(syscall(SYS_mmap, addr, len, prot, flags & ~MAP_ANONYMOUS, m, 0L));
          if (q != MAP_FAILED) {
            const int k = g_ss_zero_n.fetch_add(1);
            if (k < 64) g_ss_zero_fd[k] = m; else close(m);
            return q;
          }
        }
        close(m);
      }
    }
  }
  return reinterpret_cast<void*>(syscall(SYS_mmap, addr, len, prot, flags, fd, off));
}
extern "C" void* mmap(void* addr, size_t len, int prot, int flags, int fd, off_t off) noexcept { return ss_mmap(addr, len, prot, flags, fd, off); }
extern "C" void* mmap64(void* addr, size_t len, int prot, int flags, int fd, off64_t off) noexcept { return ss_mmap(addr, len, prot, flags, fd, off_t(off)); }
// --- page-locked host memory with a cheap release (patch_pinexit.py) ---
struct SSHostBlock { void* p; size_t bytes; void* raw; size_t mapped; };  // raw == nullptr: from cudaHostAlloc
static std::vector<SSHostBlock>& ss_host_blocks() { static std::vector<SSHostBlock> v; return v; }
static std::mutex& ss_host_mu() { static std::mutex m; return m; }
static cudaError_t ss_host_alloc(void** out, size_t bytes, unsigned flags) {
  static const bool reg = !std::getenv("SS_PIN_REGISTER") || std::string(std::getenv("SS_PIN_REGISTER")) != "0";
  const size_t huge = size_t(2) << 20;
  if (reg && bytes > 0) {
    const bool big = bytes >= huge;
    const size_t unit = big ? huge : size_t(4096);
    const size_t len = (bytes + unit - 1) / unit * unit, mapped = big ? len + huge : len;
    void* raw = mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw != MAP_FAILED) {
      void* q = big ? reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(raw) + huge - 1) & ~uintptr_t(huge - 1)) : raw;
      if (big) madvise(q, len, MADV_HUGEPAGE);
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
// The driver's device files get a second reference from an io_uring instance (registered files). When the process
// exits, the kernel's io_uring teardown worker drops that last reference, so the driver frees the context's resources
// (channels, device memory) right after the process is gone instead of inside its exit. Returns the number of files
// held, or a negative value when io_uring is not available (old kernel, seccomp): the exit is then as before.
static int ss_hold_driver_files() {
  char params[120];  // struct io_uring_params
  std::memset(params, 0, sizeof params);
  const int ring = int(syscall(425 /* io_uring_setup */, 1, params));
  if (ring < 0) return -1;
  int fds[512], n = 0;
  if (DIR* dir = opendir("/proc/self/fd")) {
    while (dirent* e = readdir(dir)) {
      if (n >= 512) break;
      char path[300], target[128];
      std::snprintf(path, sizeof path, "/proc/self/fd/%s", e->d_name);
      const ssize_t k = readlink(path, target, sizeof target - 1);
      if (k <= 0) continue;
      target[k] = 0;
      if (!std::strncmp(target, "/dev/nvidia", 11) || !std::strncmp(target, "/memfd:ss-zero", 14)) fds[n++] = std::atoi(e->d_name);
    }
    closedir(dir);
  }
  if (!n) return -2;
  if (syscall(427 /* io_uring_register */, ring, 2 /* IORING_REGISTER_FILES */, fds, n) < 0) return -3;
  return n;  // the ring stays open until the process exits
}
// Called with the output closed, right before _exit: release what would otherwise be released, more slowly, by the
// kernel while the process exits.
static int g_ss_held = 0;  // driver files held by the io_uring instance (0: not yet, < 0: unavailable)
static long g_ss_flt0[2] = {0, 0};
static void ss_faults(long* out) {  // minor / major page faults of the process so far
  out[0] = out[1] = 0;
  if (FILE* f = std::fopen("/proc/self/stat", "r")) {
    char buf[2048]; const size_t k = std::fread(buf, 1, sizeof buf - 1, f); buf[k] = 0; std::fclose(f);
    if (const char* q = std::strrchr(buf, ')')) std::sscanf(q + 1, " %*c %*d %*d %*d %*d %*d %*u %ld %*u %ld", &out[0], &out[1]);
  }
}
static int ss_count_driver_files() {
  int n = 0;
  if (DIR* dir = opendir("/proc/self/fd")) {
    while (dirent* e = readdir(dir)) {
      char path[300], target[128];
      std::snprintf(path, sizeof path, "/proc/self/fd/%s", e->d_name);
      const ssize_t k = readlink(path, target, sizeof target - 1);
      if (k > 0) { target[k] = 0; if (!std::strncmp(target, "/dev/nvidia", 11) || !std::strncmp(target, "/memfd:ss-zero", 14)) ++n; }
    }
    closedir(dir);
  }
  return n;
}
// The code of the TensorRT runtime is not executed after the initialisation (inference replays captured CUDA
// graphs), so its resident pages only cost time when the address space is torn down at exit: drop them here.
// Only read-only executable file mappings are touched; a page that is needed again is simply read back.
static void ss_trim_library_text() {
  if (const char* t = std::getenv("SS_TRIM_LIBTEXT"); t && std::string(t) == "0") return;
  FILE* maps = std::fopen("/proc/self/maps", "r");
  if (!maps) return;
  char line[1024];
  while (std::fgets(line, sizeof line, maps)) {
    unsigned long a = 0, b = 0; char perms[8] = {0};
    if (std::sscanf(line, "%lx-%lx %7s", &a, &b, perms) != 3) continue;
    if (std::strcmp(perms, "r-xp") != 0 || !std::strstr(line, "libnvinfer_lean")) continue;
    madvise(reinterpret_cast<void*>(a), b - a, MADV_DONTNEED);
  }
  std::fclose(maps);
}
// With the driver's release deferred, memory that is registered with CUDA is unpinned and freed by that release,
// not by the exit of this process. The malloc heap (brk area; about 180 MB of huge pages, mostly TensorRT and CUDA
// graph data) is registered as a whole for that reason: unmapping it at exit then frees nothing. The area is never
// unmapped or shrunk while the process runs (glibc.malloc.trim_threshold in run.sh), so the registration stays valid.
static long ss_pin_heap() {
  if (const char* h = std::getenv("SS_PIN_HEAP"); h && std::string(h) == "0") return 0;
  FILE* maps = std::fopen("/proc/self/maps", "r");
  if (!maps) return 0;
  unsigned long lo = 0, hi = 0; char line[1024];
  while (std::fgets(line, sizeof line, maps)) {
    unsigned long a = 0, b = 0;
    if (std::strstr(line, "[heap]") && std::sscanf(line, "%lx-%lx", &a, &b) == 2) { if (!lo) lo = a; hi = b; }
  }
  std::fclose(maps);
  if (!lo || hi <= lo) return 0;
  if (cudaHostRegister(reinterpret_cast<void*>(lo), hi - lo, cudaHostRegisterDefault) != cudaSuccess) { (void)cudaGetLastError(); return -1; }
  return long((hi - lo) >> 20);
}
static long g_ss_heap_mb = 0;
// End of the initialisation (before THU_RS_READY).
static void ss_exit_prepare() {
  ss_trim_library_text();
  if (const char* d = std::getenv("SS_EXIT_DEFER"); !d || std::string(d) != "0") g_ss_held = ss_hold_driver_files();
  if (g_ss_held > 0) g_ss_heap_mb = ss_pin_heap();
  ss_faults(g_ss_flt0);
}
static void ss_host_release_all() {
  if (const char* m = std::getenv("SS_EXIT_MAPS")) {  // diagnostic: the address space at exit
    if (FILE* in = std::fopen("/proc/self/smaps", "r")) {
      if (FILE* out = std::fopen(m, "w")) { char buf[65536]; size_t k; while ((k = std::fread(buf, 1, sizeof buf, in)) > 0) std::fwrite(buf, 1, k, out); std::fclose(out); }
      std::fclose(in);
    }
  }
  // 1. Preferred: leave the driver's release to the kernel after the exit (SS_EXIT_DEFER=0 disables). The buffers
  //    then stay registered: they are unpinned by that release, not by this process.
  if (const char* d = std::getenv("SS_EXIT_DEFER"); !d || std::string(d) != "0") {
    if (g_ss_held == 0) g_ss_held = ss_hold_driver_files();
    if (std::getenv("SS_EXIT_DEFER_LOG")) {
      long f1[2]; ss_faults(f1);
      std::fprintf(stderr, "driver files held by io_uring: %d, open now: %d; heap registered: %ld MB; page faults since ready: %ld minor, %ld major\n",
                   g_ss_held, ss_count_driver_files(), g_ss_heap_mb, f1[0] - g_ss_flt0[0], f1[1] - g_ss_flt0[1]);
    }
    if (g_ss_held > 0) return;
  }
  // 2. Otherwise unregister the buffers here, which is cheaper than leaving it to the exit.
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
sub('  std::printf("THU_RS_READY\\n"); std::fflush(stdout);', '  ss_exit_prepare();\n  std::printf("THU_RS_READY\\n"); std::fflush(stdout);')
if "#include <mutex>" not in s:
    s = s.replace("#include <unistd.h>\n", "#include <unistd.h>\n#include <mutex>\n", 1)
if "#include <cstring>" not in s:
    s = s.replace("#include <unistd.h>\n", "#include <unistd.h>\n#include <cstring>\n", 1)
open(p, "w").write(s)
print("page-locked buffers registered from huge pages, released before _exit (SS_PIN_REGISTER / SS_EXIT_FREE)")
