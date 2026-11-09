"""CPU decoding of the last images (run inside runtime/ after patch_first): SS_TAIL=K (default 0, off).

From the start of the timed run, SS_TAIL_THREADS low-priority threads (default 3, nice 10) decode
the entropy data of the last K images to DCT coefficients with libjpeg into a dedicated pinned
buffer (allocated before READY). When the prepare threads reach those images they only record the
buffer, and the chunk copies the coefficients to the GPU instead of running the GPU Huffman decoder
for them. Images that are not eligible fall back to the normal path. libjpeg and the GPU decoder
produce the same coefficients, so results are unchanged.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, """  ImgMeta meta[kChunk];
  int done = 0;
};""", """  ImgMeta meta[kChunk];
  const unsigned char* src[kChunk] = {};  // where CPU-decoded coefficients of each position live
  int done = 0;
};""")
s = sub(s, """static SSHuffWork g_work{};
""", """static SSHuffWork g_work{};
static unsigned char* g_tail = nullptr;  // pinned, g_tail_n * SS_COEF_BYTES
static int g_tail_n = 0;
""")
s = sub(s, """  ss_huff_alloc(&g_work, int(kChunk * (kHostSlot * 8 / SS_HUFF_SEG_BITS + 1)));
  SSHuffImage& d = g_host[0].desc[0];""", """  ss_huff_alloc(&g_work, int(kChunk * (kHostSlot * 8 / SS_HUFF_SEG_BITS + 1)));
  if (const char* t = std::getenv("SS_TAIL"); t && std::atoi(t) > 0) {
    g_tail_n = std::atoi(t);
    cuda_check(cudaHostAlloc((void**)&g_tail, size_t(g_tail_n) * SS_COEF_BYTES, 0), "tail coefficient buffer");
    std::memset(g_tail, 0, size_t(g_tail_n) * SS_COEF_BYTES);
  }
  SSHuffImage& d = g_host[0].desc[0];""")
# tail state + threads, created before the prepare threads
s = sub(s, """  auto prepare = [&]() {
    tjhandle tj = tjInitDecompress();""", """  const size_t tail_n = std::min<size_t>(size_t(g_tail_n), n), tail_begin = n - tail_n;
  std::vector<int> tail_state(tail_n, 0);  // 0 pending, 1 decoded, 2 use the normal path
  std::atomic<size_t> tail_next{0};
  auto tail_worker = [&]() {
    setpriority(PRIO_PROCESS, 0, 10);  // per-thread nice on Linux: the GPU feeding threads come first
    std::vector<unsigned char> scratch(kHostSlot);
    while (true) {
      size_t t = tail_next.fetch_add(1);
      if (t >= tail_n) break;
      { std::lock_guard<std::mutex> l(mu); if (error) break; }
      int st = 2;
      try {
        auto bytes = read_bytes(images[tail_begin + t].path);
        SSHuffImage d{};
        int cw = 0, ch = 0;
        if (!bytes.empty() && ss_huff_prepare(bytes.data(), bytes.size(), &d, scratch.data(), scratch.size()) == 0 &&
            d.width == SS_COEF_EDGE && d.height == SS_COEF_EDGE &&
            ss_decode_coef(bytes.data(), bytes.size(), reinterpret_cast<short*>(g_tail + t * SS_COEF_BYTES), SS_COEF_BYTES, &cw, &ch) == 0)
          st = 1;
      } catch (...) { st = 2; }
      std::lock_guard<std::mutex> l(mu); tail_state[t] = st; cv.notify_all();
    }
  };
  auto prepare = [&]() {
    tjhandle tj = tjInitDecompress();""")
s = sub(s, """        auto bytes = read_bytes(images[idx].path);
        unsigned char* slot = h.slots + size_t(pos) * kHostSlot;""", """        if (idx >= tail_begin) {  // decoded (or being decoded) by a tail thread
          size_t t = idx - tail_begin;
          std::unique_lock<std::mutex> lock(mu);
          cv.wait(lock, [&] { return error || tail_state[t] != 0; });
          if (error) break;
          if (tail_state[t] == 1) {
            ImgMeta tm; tm.width = SS_COEF_EDGE; tm.height = SS_COEF_EDGE; tm.eligible = 2; tm.bytes = SS_COEF_BYTES;
            std::memset(&h.desc[pos], 0, sizeof(SSHuffImage));
            h.src[pos] = g_tail + t * SS_COEF_BYTES;
            h.meta[pos] = tm; ++h.done; cv.notify_all();
            continue;
          }
        }
        h.src[pos] = h.slots + size_t(pos) * kHostSlot;
        auto bytes = read_bytes(images[idx].path);
        unsigned char* slot = h.slots + size_t(pos) * kHostSlot;""")
s = sub(s, """  for (int i = 0; i < kWorkers; ++i) threads.emplace_back(prepare);""", """  static const int tail_threads = std::getenv("SS_TAIL_THREADS") ? std::max(1, std::atoi(std::getenv("SS_TAIL_THREADS"))) : 3;
  for (int i = 0; tail_n && i < tail_threads; ++i) threads.emplace_back(tail_worker);
  for (int i = 0; i < kWorkers; ++i) threads.emplace_back(prepare);""")
n1 = s.count("h.slots + size_t(i) * kHostSlot, SS_COEF_BYTES,")
s = s.replace("h.slots + size_t(i) * kHostSlot, SS_COEF_BYTES,", "h.src[i], SS_COEF_BYTES,")
n2 = s.count("h.slots + size_t(i) * kHostSlot,\n                                     SS_COEF_BYTES,")
s = s.replace("h.slots + size_t(i) * kHostSlot,\n                                     SS_COEF_BYTES,", "h.src[i],\n                                     SS_COEF_BYTES,")
assert n1 == 1 and n2 == 1, (n1, n2)
if "#include <sys/resource.h>" not in s:
    s = "#include <sys/resource.h>\n" + s
open(p, "w").write(s)
print("tail patched")
