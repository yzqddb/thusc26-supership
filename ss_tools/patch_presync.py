"""CPU Huffman synchronisation for later chunks (run inside runtime/ after patch_fastio).

The prepare threads are mostly idle once the first chunks are read. For chunks >= SS_SYNC_FROM they also
walk the entropy data once (ss_huff_cpu_sync: symbol lengths only, nothing is stored) and record the exact
state at every segment start. The GPU then skips its synchronisation passes for that chunk and only runs
the coefficient-writing pass from those states. The states are the fixed point the GPU passes converge
to, so the decoded coefficients are identical. SS_SYNC_FROM (default SS_SYNC_FROM_DEFAULT; a value >=
the number of chunks disables it), SS_SYNC_MOD / SS_SYNC_PHASE select every MOD-th chunk.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()
# more host chunk buffers = the prepare threads may work further ahead of the GPU (a chunk has
# kHostBufs - 2 chunk periods to be read and synchronised)
s = sub(s, "constexpr int kHostBufs = 3;", """#ifndef SS_HUFF_HOST_BUFS
#define SS_HUFF_HOST_BUFS 3
#endif
constexpr int kHostBufs = SS_HUFF_HOST_BUFS;""")
s = sub(s, """  const unsigned char* src[kChunk] = {};  // where CPU-decoded coefficients of each position live
  int done = 0;
};""", """  const unsigned char* src[kChunk] = {};  // where CPU-decoded coefficients of each position live
  int done = 0;
  int* rec = nullptr;     // pinned, kChunk * kMaxSeg * 4: CPU-synchronised segment states of each position
  int* starts = nullptr;  // pinned, kChunk * kMaxSeg
};
constexpr size_t kMaxSeg = kHostSlot * 8 / SS_HUFF_SEG_BITS + 1;""")
s = sub(s, """    std::memset(g_host[b].slots, 0, kChunk * kHostSlot);
    std::memset(g_host[b].desc, 0, kChunk * sizeof(SSHuffImage));
  }""", """    std::memset(g_host[b].slots, 0, kChunk * kHostSlot);
    std::memset(g_host[b].desc, 0, kChunk * sizeof(SSHuffImage));
    cuda_check(cudaHostAlloc((void**)&g_host[b].rec, kChunk * kMaxSeg * 4 * sizeof(int), 0), "huff host records");
    cuda_check(cudaHostAlloc((void**)&g_host[b].starts, kChunk * kMaxSeg * sizeof(int), 0), "huff host starts");
    std::memset(g_host[b].rec, 0, kChunk * kMaxSeg * 4 * sizeof(int));
    std::memset(g_host[b].starts, 0, kChunk * kMaxSeg * sizeof(int));
  }""")
s = sub(s, """  cuda_check(cudaStreamSynchronize(st), "huff warm-up");
  std::memset(&d, 0, sizeof(d));""", """  ss_huff_cpu_sync(&d, g_host[0].slots, g_host[0].rec, g_host[0].starts);
  ss_huff_launch_presync(g_dev_desc[0], g_dev_raw[0], SS_RAW_STRIDE, 1, 1, reinterpret_cast<short*>(g_dev_coef[0]),
                         SS_RAW_STRIDE / 2, &g_work, g_host[0].rec, g_host[0].starts, st);
  cuda_check(cudaStreamSynchronize(st), "huff warm-up");
  std::memset(&d, 0, sizeof(d));""")
s = sub(s, """  auto prepare = [&]() {""", """#ifndef SS_SYNC_FROM_DEFAULT
#define SS_SYNC_FROM_DEFAULT 1000000000
#endif
  static const size_t sync_from = std::getenv("SS_SYNC_FROM") ? size_t(std::max(0, std::atoi(std::getenv("SS_SYNC_FROM")))) : size_t(SS_SYNC_FROM_DEFAULT);
  static const size_t sync_mod = std::getenv("SS_SYNC_MOD") ? size_t(std::max(1, std::atoi(std::getenv("SS_SYNC_MOD")))) : 1;
  static const size_t sync_phase = std::getenv("SS_SYNC_PHASE") ? size_t(std::max(0, std::atoi(std::getenv("SS_SYNC_PHASE")))) : 0;
  // SS_SYNC_FRAC=p (0 < p <= 1, overrides SS_SYNC_MOD): chunk c >= SS_SYNC_FROM is CPU-synchronised when
  // floor((c + 1) p) > floor(c p), i.e. a share p of the chunks, spread evenly.
  static const double sync_frac = std::getenv("SS_SYNC_FRAC") ? std::atof(std::getenv("SS_SYNC_FRAC")) : 0.0;
  auto sync_chunk = [&](size_t c) {
    if (c < sync_from) return false;
    if (sync_frac > 0) return (long long)((double)(c + 1) * sync_frac) != (long long)((double)c * sync_frac);
    return c % sync_mod == sync_phase % sync_mod;
  };
  auto prepare = [&]() {""")
s = sub(s, """          m.width = d.width; m.height = d.height; m.eligible = 1; m.bytes = ss_huff_entropy_bytes(&d);
        } else {""", """          m.width = d.width; m.height = d.height; m.eligible = 1; m.bytes = ss_huff_entropy_bytes(&d);
          if (sync_chunk(c)) {
            if (size_t(d.nseg) > kMaxSeg) throw std::runtime_error("unexpected segment count");
            ss_huff_cpu_sync(&d, slot, h.rec + size_t(pos) * kMaxSeg * 4, h.starts + size_t(pos) * kMaxSeg);
          }
        } else {""")
old_launch = """    ss_huff_launch(dev_desc[b], dev_raw[b], SS_RAW_STRIDE, m, total, reinterpret_cast<short*>(dev_coef[b]),
                   SS_RAW_STRIDE / 2, &work, huff_passes, hs);
    // CPU-decoded coefficients go straight into the payload buffer, after the decoder cleared it"""
s = sub(s, old_launch, """    if (sync_chunk(c)) {
      for (int i = 0; i < m; ++i)
        if (h.meta[i].eligible == 1 && h.desc[i].nseg > 0) {
          cuda_check(cudaMemcpyAsync(work.rec_a + h.desc[i].seg0, h.rec + size_t(i) * kMaxSeg * 4, size_t(h.desc[i].nseg) * 4 * sizeof(int),
                                     cudaMemcpyHostToDevice, hs), "segment records");
          cuda_check(cudaMemcpyAsync(work.starts + h.desc[i].seg0, h.starts + size_t(i) * kMaxSeg, size_t(h.desc[i].nseg) * sizeof(int),
                                     cudaMemcpyHostToDevice, hs), "segment starts");
        }
      ss_huff_launch_presync(dev_desc[b], dev_raw[b], SS_RAW_STRIDE, m, total, reinterpret_cast<short*>(dev_coef[b]),
                             SS_RAW_STRIDE / 2, &work, nullptr, nullptr, hs);
    } else
    ss_huff_launch(dev_desc[b], dev_raw[b], SS_RAW_STRIDE, m, total, reinterpret_cast<short*>(dev_coef[b]),
                   SS_RAW_STRIDE / 2, &work, huff_passes, hs);
    // CPU-decoded coefficients go straight into the payload buffer, after the decoder cleared it""")
# ---- prepare threads take up to SS_SYNC_WAYS images of a synchronised chunk and track them in one interleaved loop
pa = s.index("  auto prepare = [&]() {"); pb = s.index("    if (tj) tjDestroy(tj);", pa)
body = s[pa:pb]
def bsub(old, new, count=1):
    global body
    assert body.count(old) >= count, old[:100]
    body = body.replace(old, new)
bsub("""        size_t idx = next.fetch_add(1);
        if (idx >= n) break;
        size_t c = chunk_of(idx);
""", """        size_t idx, take = 1;
        for (;;) {
          idx = next.load();
          if (idx >= n) break;
          const size_t c0 = chunk_of(idx);
          take = 1;
          if (sync_chunk(c0) && tail_n == 0)
            take = std::min<size_t>({sync_ways, chunk_begin(c0) + chunk_cap(c0) - idx, n - idx});
          if (next.compare_exchange_weak(idx, idx + take)) break;
        }
        if (idx >= n) break;
        struct Pending { HostChunk* h; int pos; ImgMeta m; };
        Pending pend[SS_HUFF_SYNC_WAYS]; int npend = 0; bool stop = false;
        for (size_t gi = 0; gi < take; ++gi, ++idx) {
        size_t c = chunk_of(idx);
""")
bsub("          if (error) break;\n", "          if (error) { stop = true; break; }\n", 2)
bsub("""          if (sync_chunk(c)) {
            if (size_t(d.nseg) > kMaxSeg) throw std::runtime_error("unexpected segment count");
            ss_huff_cpu_sync(&d, slot, h.rec + size_t(pos) * kMaxSeg * 4, h.starts + size_t(pos) * kMaxSeg);
          }
""", """          if (sync_chunk(c) && size_t(d.nseg) > kMaxSeg) throw std::runtime_error("unexpected segment count");
""")
bsub("""        std::lock_guard<std::mutex> lock(mu);
        h.meta[pos] = m; ++h.done; cv.notify_all();
      }
    } catch (...) {""", """        if (sync_chunk(c)) { pend[npend++] = Pending{&h, pos, m}; continue; }
        std::lock_guard<std::mutex> lock(mu);
        h.meta[pos] = m; ++h.done; cv.notify_all();
        }  // images of this claim
        if (npend) {
          const SSHuffImage* ii[SS_HUFF_SYNC_WAYS]; const unsigned char* ee[SS_HUFF_SYNC_WAYS]; int* rr[SS_HUFF_SYNC_WAYS]; int* ss[SS_HUFF_SYNC_WAYS];
          int k = 0;
          for (int q = 0; q < npend; ++q)
            if (pend[q].m.eligible == 1) {
              HostChunk& hh = *pend[q].h; const int pp = pend[q].pos;
              ii[k] = &hh.desc[pp]; ee[k] = hh.slots + size_t(pp) * kHostSlot;
              rr[k] = hh.rec + size_t(pp) * kMaxSeg * 4; ss[k] = hh.starts + size_t(pp) * kMaxSeg; ++k;
            }
          if (k) ss_huff_cpu_sync_multi(k, ii, ee, rr, ss);
          std::lock_guard<std::mutex> lock(mu);
          for (int q = 0; q < npend; ++q) { pend[q].h->meta[pend[q].pos] = pend[q].m; ++pend[q].h->done; }
          cv.notify_all();
        }
        if (stop) break;
      }
    } catch (...) {""")
s = s[:pa] + body + s[pb:]
s = sub(s, "  auto sync_chunk = [&](size_t c) {", """  static const size_t sync_ways = std::getenv("SS_SYNC_WAYS") ? size_t(std::min(SS_HUFF_SYNC_WAYS, std::max(1, std::atoi(std::getenv("SS_SYNC_WAYS"))))) : size_t(SS_HUFF_SYNC_WAYS);
  auto sync_chunk = [&](size_t c) {""")
open(p, "w").write(s)
print("presync patched")
