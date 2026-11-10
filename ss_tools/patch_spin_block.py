"""Blocking variant of the pre-created prepare threads (patch_spinpool.py): SS_PREP_SPIN=2 makes the pool
threads sleep on a condition variable until the request instead of spinning. Run after patch_spinpool.py."""
p = "supership_cuda_variable.cpp"; s = open(p).read()
def sub(old, new):
    global s
    assert old in s, old[:90]
    s = s.replace(old, new, 1)
sub("""struct SpinPool {
  std::vector<std::thread> threads; std::atomic<int> go{0}, running{0}; bool used = false;
  std::function<void()> job;
  void start(int n) {
    for (int i = 0; i < n; ++i) threads.emplace_back([this] {
      while (!go.load(std::memory_order_acquire)) { for (int k = 0; k < 64; ++k) __builtin_ia32_pause(); sched_yield(); }
      job();""", """struct SpinPool {
  std::vector<std::thread> threads; std::atomic<int> go{0}, running{0}; bool used = false;
  std::function<void()> job;
  bool blocking = false; std::mutex m; std::condition_variable cv;
  void start(int n) {
    for (int i = 0; i < n; ++i) threads.emplace_back([this] {
      if (blocking) { std::unique_lock<std::mutex> l(m); cv.wait(l, [this] { return go.load(std::memory_order_acquire) != 0; }); }
      else while (!go.load(std::memory_order_acquire)) { for (int k = 0; k < 64; ++k) __builtin_ia32_pause(); sched_yield(); }
      job();""")
sub("""    go.store(1, std::memory_order_release);
  }""", """    if (blocking) { { std::lock_guard<std::mutex> l(m); go.store(1, std::memory_order_release); } cv.notify_all(); }
    else go.store(1, std::memory_order_release);
  }""")
sub("""  g_spin_on = !(std::getenv("SS_PREP_SPIN") && std::string(std::getenv("SS_PREP_SPIN")) == "0");
  if (g_spin_on) g_spin_pool.start(kWorkers);""", """  {
    const char* v = std::getenv("SS_PREP_SPIN");
    const std::string mode = v ? std::string(v) : std::string("2");   // 0 off, 1 spin, 2 block (default)
    g_spin_on = mode != "0";
    g_spin_pool.blocking = mode == "2";
  }
  if (g_spin_on) g_spin_pool.start(kWorkers);""")
open(p, "w").write(s); print("blocking pool patched")
