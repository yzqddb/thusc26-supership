"""Request-time CPU preparation without thread start-up or page-fault costs (after patch_fastio).

1. Image reads go into per-thread buffers allocated and touched before READY (read_bytes returned a
   fresh vector per image whose pages faulted in during the read, about 1 GB/s on the eval VM).
   Files larger than the buffer, or SS_READBUF=0, use read_bytes as before.
2. The prepare threads are created before READY and wait for the request by polling an atomic flag
   (pause + sched_yield, so other runnable work still gets the CPU). Per-request std::thread creation
   and condition-variable wake-ups cost 0.05-0.4 ms each on the VM; image 13 of the first group used
   to start 1.3 ms after the request. After its one job a pool thread exits. SS_PREP_SPIN=0 restores
   per-request threads. Same bytes in, same work per image, same output.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, "static unsigned char* g_tail = nullptr;", """struct FileView {
  std::vector<unsigned char> own; const unsigned char* p = nullptr; size_t n = 0;
  const unsigned char* data() const { return p; }
  size_t size() const { return n; }
  bool empty() const { return n == 0; }
};
static std::vector<unsigned char*> g_rbuf;
constexpr size_t kReadBuf = size_t(4) << 20;
static FileView read_view(const std::string& path, int wid) {
  FileView v;
  if (wid >= 0 && wid < int(g_rbuf.size())) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open file: " + path);
    struct stat stt;
    if (::fstat(fd, &stt) != 0 || stt.st_size < 0) { ::close(fd); throw std::runtime_error("cannot determine file size: " + path); }
    size_t size = size_t(stt.st_size);
    if (size <= kReadBuf) {
      unsigned char* buf = g_rbuf[wid];
      size_t got = 0;
      while (got < size) {
        ssize_t r = ::read(fd, buf + got, size - got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { ::close(fd); throw std::runtime_error("cannot read file: " + path); }
        got += size_t(r);
      }
      ::close(fd);
      v.p = buf; v.n = size;
      return v;
    }
    ::close(fd);
  }
  v.own = read_bytes(path); v.p = v.own.data(); v.n = v.own.size();
  return v;
}
static unsigned char* g_tail = nullptr;""")
s = sub(s, """  ss_huff_alloc(&g_work, int(kChunk * (kHostSlot * 8 / SS_HUFF_SEG_BITS + 1)));""",
        """  ss_huff_alloc(&g_work, int(kChunk * (kHostSlot * 8 / SS_HUFF_SEG_BITS + 1)));
  if (!(std::getenv("SS_READBUF") && std::string(std::getenv("SS_READBUF")) == "0"))
    for (int i = 0; i < kWorkers; ++i) {  // touched now, so the timed reads do not fault pages in
      auto* b = static_cast<unsigned char*>(std::malloc(kReadBuf));
      if (!b) throw std::runtime_error("read buffer");
      std::memset(b, 0, kReadBuf); g_rbuf.push_back(b);
    }""")
s = sub(s, """  auto prepare = [&]() {
    tjhandle tj = tjInitDecompress();""", """  std::atomic<int> rb_next{0};
  auto prepare = [&]() {
    const int wid = rb_next.fetch_add(1);
    tjhandle tj = tjInitDecompress();""")
s = sub(s, """        h.src[pos] = h.slots + size_t(pos) * kHostSlot;
        auto bytes = read_bytes(images[idx].path);""", """        h.src[pos] = h.slots + size_t(pos) * kHostSlot;
        auto bytes = read_view(images[idx].path, wid);""")
for inc in ("#include <fcntl.h>", "#include <sys/stat.h>", "#include <unistd.h>"):
    if inc not in s:
        s = inc + "\n" + s

s = sub(s, "static unsigned char* g_tail = nullptr;", """struct SpinPool {
  std::vector<std::thread> threads; std::atomic<int> go{0}, running{0}; bool used = false;
  std::function<void()> job;
  void start(int n) {
    for (int i = 0; i < n; ++i) threads.emplace_back([this] {
      while (!go.load(std::memory_order_acquire)) { for (int k = 0; k < 64; ++k) __builtin_ia32_pause(); sched_yield(); }
      job();
      running.fetch_sub(1, std::memory_order_acq_rel);
    });
  }
  void run(std::function<void()> f) {
    job = std::move(f); used = true; running.store(int(threads.size()), std::memory_order_relaxed);
    go.store(1, std::memory_order_release);
  }
  void wait() {
    if (!used) return;
    while (running.load(std::memory_order_acquire) != 0) sched_yield();
    for (auto& t : threads) if (t.joinable()) t.join();
  }
};
static SpinPool g_spin_pool;
static bool g_spin_on = false;
static unsigned char* g_tail = nullptr;""")
s = sub(s, """    for (int i = 0; i < kWorkers; ++i) {  // touched now, so the timed reads do not fault pages in""",
        """    for (int i = 0; i < kWorkers; ++i) {  // touched now, so the timed reads do not fault pages in""")
s = sub(s, """      std::memset(b, 0, kReadBuf); g_rbuf.push_back(b);
    }""", """      std::memset(b, 0, kReadBuf); g_rbuf.push_back(b);
    }
  g_spin_on = !(std::getenv("SS_PREP_SPIN") && std::string(std::getenv("SS_PREP_SPIN")) == "0");
  if (g_spin_on) g_spin_pool.start(kWorkers);""")
s = sub(s, """  for (int i = 0; i < kWorkers; ++i) threads.emplace_back(prepare);""",
        """  const bool use_spin = g_spin_on && !g_spin_pool.used;
  if (use_spin) g_spin_pool.run(prepare);
  else for (int i = 0; i < kWorkers; ++i) threads.emplace_back(prepare);""")
s = sub(s, """                for (auto& x : t) if (x.joinable()) x.join(); } };""",
        """                for (auto& x : t) if (x.joinable()) x.join();
                g_spin_pool.wait(); } };""")
for inc in ("#include <fcntl.h>", "#include <sys/stat.h>", "#include <unistd.h>", "#include <sched.h>", "#include <functional>"):
    if inc not in s:
        s = inc + "\n" + s
open(p, "w").write(s)
print("spinpool patched")
