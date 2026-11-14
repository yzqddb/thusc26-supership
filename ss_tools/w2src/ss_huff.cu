// Parallel Huffman decoding of baseline 4:2:0 JPEG scans on the GPU.
#include "ss_huff.h"
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <sys/mman.h>

namespace {

__constant__ int kZigzag[64] = {0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
                                12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
                                35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
                                58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

// Entropy data is 4-byte aligned per image and zero padded by at least 8 bytes.
// Image descriptors live in a separate device array; entropy data of image i at raw + i * stride.
__device__ const SSHuffImage* g_imgs_unused;
#define IMG(raw, stride, i) (imgs[(i)])
#define DATA(raw, stride, i) ((raw) + (size_t)(i) * (stride))
__device__ __forceinline__ int image_of(const SSHuffImage* imgs, int n, int g) {
  int lo = 0, hi = n - 1;
  while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (imgs[mid].seg0 <= g) lo = mid; else hi = mid - 1; }
  return lo;
}

__device__ __forceinline__ unsigned peek32(const unsigned char* d, long long nbytes, long long p) {
  (void)nbytes;
  const unsigned* w = reinterpret_cast<const unsigned*>(d) + (p >> 5);
  unsigned a = __byte_perm(__ldg(w), 0, 0x0123), b = __byte_perm(__ldg(w + 1), 0, 0x0123);
  int sh = (int)(p & 31);
  return sh ? (a << sh) | (b >> (32 - sh)) : a;
}

struct St { long long p; int blk; int z; };

__device__ __forceinline__ int4 volatile_load(const int4* p) {
  const volatile int* q = reinterpret_cast<const volatile int*>(p);
  return make_int4(q[0], q[1], q[2], q[3]);
}
__device__ __forceinline__ void volatile_store(int4* p, int4 v) {
  volatile int* q = reinterpret_cast<volatile int*>(p);
  q[0] = v.x; q[1] = v.y; q[2] = v.z; q[3] = v.w;
}

#ifndef SS_HUFF_HOPS
#define SS_HUFF_HOPS 64
#endif

__device__ __forceinline__ int comp_of(int blk) { return blk < 4 ? 0 : blk - 3; }

// One symbol. Outputs: zz (zig-zag index of a value, -1 if none), s (value bit count), v (raw bits),
// started (true when this symbol was a DC, i.e. a new block began).
__device__ __forceinline__ void step(const SSHuffImage& im, const unsigned char* d, long long nbytes, St& st,
                                     int& zz, int& s, unsigned& v, bool& started) {
  int c = comp_of(st.blk);
  const SSHuffTable& t = im.tab[st.z == 0 ? im.dc[c] : im.ac[c]];
  unsigned look = peek32(d, nbytes, st.p);
  int len = 16, sym = 0;
  unsigned short fast = t.lut[look >> 23];
  if (fast) { len = fast >> 8; sym = fast & 255; }
  else for (int l = 10; l <= 16; ++l) {
    int code = (int)(look >> (32 - l));
    if (t.maxcode[l] >= 0 && code <= t.maxcode[l]) {
      len = l;
      int idx = code + t.valoff[l];
      sym = t.val[idx & 255];
      break;
    }
  }
  st.p += len;
  started = st.z == 0;
  zz = -1; s = 0; v = 0;
  if (st.z == 0) {
    s = sym & 15;
    zz = 0;
    if (s) v = (len + s <= 32) ? ((look << len) >> (32 - s)) : (peek32(d, nbytes, st.p) >> (32 - s));
    st.p += s;
    st.z = 1;
  } else {
    int r = sym >> 4;
    s = sym & 15;
    if (s) {
      st.z += r;
      if (st.z < 64) zz = st.z;
      v = (len + s <= 32) ? ((look << len) >> (32 - s)) : (peek32(d, nbytes, st.p) >> (32 - s));
      st.p += s;
      st.z += 1;
    } else if (r == 15) {
      st.z += 16;
    } else {
      st.z = 64;
    }
  }
  if (st.z >= 64) {
    st.z = 0;
    st.blk = st.blk == 5 ? 0 : st.blk + 1;
  }
}

#ifndef SS_HUFF_LEAN
#define SS_HUFF_LEAN 1
#endif
// Combined-table entry of the next symbol (bits | advance << 5 | value bits << 12) and the lookahead it was read from.
__device__ __forceinline__ unsigned lean_entry(const SSHuffImage& im, const unsigned char* d, const St& st, unsigned& look) {
  look = peek32(d, 0, st.p);
  const int c = comp_of(st.blk), isdc = st.z == 0;
  unsigned e = im.comb[c * 2 + isdc][look >> 23];
  if (e == 0) {  // code longer than 9 bits
    const SSHuffTable& t = im.tab[isdc ? im.dc[c] : im.ac[c]];
    int len = 16, sym = 0;
    for (int l = 10; l <= 16; ++l) {
      int code = (int)(look >> (32 - l));
      if (t.maxcode[l] >= 0 && code <= t.maxcode[l]) { len = l; sym = t.val[(code + t.valoff[l]) & 255]; break; }
    }
    const int s = sym & 15, r = sym >> 4;
    const int adv = isdc ? 1 : (s ? r + 1 : (r == 15 ? 16 : 64));
    e = (unsigned)(len + s) | ((unsigned)adv << 5) | ((unsigned)s << 12);
  }
  return e;
}
// State update of one symbol (same result as step()).
__device__ __forceinline__ void lean_advance(St& st, unsigned e) {
  st.p += e & 31;
  st.z += (int)((e >> 5) & 127);
  if (st.z >= 64) { st.z = 0; st.blk = st.blk == 5 ? 0 : st.blk + 1; }
}

__device__ __forceinline__ int extend(unsigned v, int s) {
  int x = (int)v;
  return s == 0 ? 0 : (x < (1 << (s - 1)) ? x - (1 << s) + 1 : x);
}

__device__ __forceinline__ int4 pack(const St& st) {
  return make_int4((int)(st.p & 0xffffffff), (int)(st.p >> 32), st.blk, st.z);
}
__device__ __forceinline__ St unpack(int4 r) {
  St st; st.p = ((long long)(unsigned)r.x) | ((long long)r.y << 32); st.blk = r.z; st.z = r.w; return st;
}

// Iterative synchronisation, in place: segment g starts from rec[g] and decodes until the first
// symbol starting at or after its end, which becomes rec[g + 1]. Only segments whose start state
// changed are recomputed. Reads may race with the neighbour's update in the same pass; a pass in
// which no state changes is a fixed point, which is what the host checks for.
#ifndef SS_HUFF_STALE
#define SS_HUFF_STALE 0
#endif
// SS_HUFF_DCFOLD: DC prediction without a separate pass over all blocks. The synchronisation passes, which decode
// every symbol of a segment from its start state anyway, also sum the decoded DC differences per component (stored
// with the block count); k_scan turns them into each segment's DC predictors (exclusive prefix per image and
// component, in decode order) and k_write stores absolute DC values (int running sum cast to int16, as k_dc did).
// Every DC symbol belongs to the one segment that decodes it in both places, so each block gets k_dc's value.
#ifndef SS_HUFF_DCFOLD
#define SS_HUFF_DCFOLD 0
#endif
// DC difference of a DC symbol from its combined-table entry and the lookahead it was read from
__device__ __forceinline__ int dc_diff(const unsigned char* d, long long p, unsigned e, unsigned look) {
  const int sbits = (int)(e >> 12);
  if (!sbits) return 0;
  const int len = (int)(e & 31) - sbits;
  const unsigned v = (len + sbits <= 32) ? ((look << len) >> (32 - sbits)) : (peek32(d, 0, p + len) >> (32 - sbits));
  return extend(v, sbits);
}
__global__ void k_sync(const SSHuffImage* imgs, const unsigned char* raw, size_t stride, int n, int total,
                       int4* rec, unsigned char* dirty, int* flag, int first_pass, int* counts, int4* dcsum) {
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= total) return;
  if (!first_pass) {
    if (!dirty[g]) return;
    dirty[g] = 0;
  }
  int i = image_of(imgs, n, g);
  const SSHuffImage& im = imgs[i];
  int j = g - im.seg0;
  const unsigned char* d = DATA(raw, stride, i);
  long long nbytes = (im.nbits + 7) >> 3;
  St st;
  if (j == 0) { st.p = 0; st.blk = 0; st.z = 0; }
  else if (first_pass) { st.p = (long long)j * SS_HUFF_SEG_BITS; st.blk = 0; st.z = 0; }
  else st = unpack(volatile_load(rec + g));
  // After the first pass, a thread whose end state changed goes on decoding the following segments
  // itself (up to SS_HUFF_HOPS of them) instead of leaving each one to the next pass. Every changed
  // start state is still marked dirty, and convergence is still a pass in which no state changes,
  // so the decoded result is the same.
  for (int hop = 0;; ++hop) {
    bool last = j == im.nseg - 1;
    long long end = last ? im.nbits : (long long)(j + 1) * SS_HUFF_SEG_BITS;
    int nb = 0;
#if SS_HUFF_STALE
    const int4 start4 = pack(st);
#endif
#if SS_HUFF_LEAN && SS_HUFF_DCFOLD == 1
    int dy = 0, dcb = 0, dcr = 0;
    while (st.p < end) {
      unsigned look; const unsigned e = lean_entry(im, d, st, look);
      if (st.z == 0) {
        ++nb;
        const int dv = dc_diff(d, st.p, e, look);
        if (st.blk < 4) dy += dv; else if (st.blk == 4) dcb += dv; else dcr += dv;
      }
      lean_advance(st, e);
    }
#elif SS_HUFF_LEAN
    while (st.p < end) { unsigned look; const unsigned e = lean_entry(im, d, st, look); nb += st.z == 0; lean_advance(st, e); }
#else
    int zz, s; unsigned v; bool started;
    while (st.p < end) { step(im, d, nbytes, st, zz, s, v, started); nb += started; }
#endif
#if SS_HUFF_STALE
    // A newer start state was stored for this segment while it was being decoded (a chain from the left got
    // here): that writer decodes the segment from the newer state, so this thread's result is stale and is
    // not stored (a stale write would undo the newer one). Convergence is still a pass with no change.
    if (!first_pass) {
      const int4 now = volatile_load(rec + g);
      if (now.x != start4.x || now.y != start4.y || now.z != start4.z || now.w != start4.w) return;
    }
#endif
    counts[g] = nb;
#if SS_HUFF_LEAN && SS_HUFF_DCFOLD == 1
    dcsum[g] = make_int4(dy, dcb, dcr, 0);
#else
    (void)dcsum;
#endif
    if (last) return;
    int4 r = pack(st);
    int4 old = volatile_load(rec + g + 1);
    bool changed = r.x != old.x || r.y != old.y || r.z != old.z || r.w != old.w;
    if (!first_pass && !changed) return;
    volatile_store(rec + g + 1, r);
    dirty[g + 1] = 1;    // still recomputed by its own thread next pass: the walk only speeds up propagation
    *flag = 1;
    if (first_pass || hop >= SS_HUFF_HOPS) return;
    ++g; ++j;            // continue with the next segment from its new start state
  }
}

#if SS_HUFF_ES && SS_HUFF_LEAN
// Multi-phase early stop (ss_huff_launch_mp). A guessed segment start (bit j * SEG, z = 0) reaches the bit
// boundaries of the true symbols within a few dozen bits, but the block-in-MCU phase it guessed is usually
// wrong for a thousand bits or more. Pass 1 therefore decodes every segment from nph phases and records the state
// at each block start of each of those paths. In later passes a decode that reaches one of these states continues
// exactly as that path did, so it stops there and takes the path's end state and block count. With all six phases
// a decode from the true start meets a recorded path within about 150 bits (simulated on reference images);
// the fixed point and the counts are those of a full decode.
#ifdef SS_HUFF_ES_DBG
__device__ unsigned long long g_dbg[4];   // segment decodes, early stops, bits decoded, hops
__global__ void k_dbg(int tag) { printf("ES dbg pass %d: decodes %llu stops %llu bits %llu hops %llu\n", tag, g_dbg[0], g_dbg[1], g_dbg[2], g_dbg[3]); g_dbg[0] = g_dbg[1] = g_dbg[2] = g_dbg[3] = 0; }
#endif
#define SS_ES_K1 32   // checkpoints kept per phase path (the first ones: a decode usually stops early)
#define SS_ES_K 64    // merged per segment
__constant__ int kEsPhase[6] = {0, 2, 4, 5, 1, 3};

// pass 1: thread (g, ph); per-phase entries: (offset << 3 | blk) | blocks before << 16
__global__ void k_sync1_mp(const SSHuffImage* imgs, const unsigned char* raw, size_t stride, int n, int total, int nph,
                           int4* rec, unsigned char* dirty, int* flag, int* counts,
                           unsigned* l1, unsigned char* n1, int4* es_end, int* es_cnt) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total * nph) return;
  const int g = t / nph, ph = t - g * nph;
  const int i = image_of(imgs, n, g);
  const SSHuffImage& im = imgs[i];
  const int j = g - im.seg0;
  if (j == 0 && ph > 0) { n1[t] = 0; return; }   // the first segment's start is known
  const unsigned char* d = DATA(raw, stride, i);
  const long long sbase = (long long)j * SS_HUFF_SEG_BITS;
  const bool last = j == im.nseg - 1;
  const long long end = last ? im.nbits : sbase + SS_HUFF_SEG_BITS;
  St st; st.p = sbase; st.blk = j == 0 ? 0 : kEsPhase[ph]; st.z = 0;
  unsigned* L = l1 + (size_t)t * SS_ES_K1;
  int nb = 0, nc = 0;
  while (st.p < end) {
    unsigned look; const unsigned e = lean_entry(im, d, st, look);
    if (st.z == 0) {
      const long long off = st.p - sbase;
      if (nc < SS_ES_K1 && off < 1024) L[nc++] = ((unsigned)off << 3 | (unsigned)st.blk) | ((unsigned)nb << 16);
      ++nb;
    }
    lean_advance(st, e);
  }
  n1[t] = (unsigned char)nc; es_end[t] = pack(st); es_cnt[t] = nb;
  if (ph == 0) {   // phase 0 is the ordinary pass 1
    counts[g] = nb;
    if (!last) { volatile_store(rec + g + 1, pack(st)); dirty[g + 1] = 1; *flag = 1; }
  }
}

// merge the phase paths' checkpoints of each segment into one list sorted by (offset, blk); equal states keep one
// entry (their continuations are identical). Merged entries: key | phase << 13 | blocks before << 16.
__global__ void k_merge(int total, int nph, const unsigned* l1, const unsigned char* n1, unsigned* ck, unsigned char* nck) {
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= total) return;
  int pos[6] = {0, 0, 0, 0, 0, 0}, cnt = 0;
  unsigned lastkey = 0xffffffffu;
  unsigned* out = ck + (size_t)g * SS_ES_K;
  while (cnt < SS_ES_K) {
    int best = -1; unsigned bk = 0xffffffffu, be = 0;
    for (int ph = 0; ph < nph; ++ph) {
      if (pos[ph] < n1[g * nph + ph]) {
        const unsigned e = l1[(size_t)(g * nph + ph) * SS_ES_K1 + pos[ph]];
        if ((e & 8191u) < bk) { bk = e & 8191u; best = ph; be = e; }
      }
    }
    if (best < 0) break;
    ++pos[best];
    if (bk == lastkey) continue;
    lastkey = bk;
    out[cnt++] = bk | ((unsigned)best << 13) | (be & 0xffff0000u);
  }
  nck[g] = (unsigned char)cnt;
}

// passes >= 2 with the merged checkpoints (as k_sync, plus the early stop; stale results are never stored)
__global__ void k_sync_es(const SSHuffImage* imgs, const unsigned char* raw, size_t stride, int n, int total, int nph,
                          int4* rec, unsigned char* dirty, int* flag, int* counts,
                          const unsigned* ck, const unsigned char* nck, const int4* es_end, const int* es_cnt) {
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= total) return;
  if (!dirty[g]) return;
  dirty[g] = 0;
  const int i = image_of(imgs, n, g);
  const SSHuffImage& im = imgs[i];
  int j = g - im.seg0;
  const unsigned char* d = DATA(raw, stride, i);
  St st = unpack(volatile_load(rec + g));
  const uint4 z4 = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
  for (int hop = 0;; ++hop) {
    const bool last = j == im.nseg - 1;
    const long long sbase = (long long)j * SS_HUFF_SEG_BITS;
    const long long end = last ? im.nbits : sbase + SS_HUFF_SEG_BITS;
    const int4 start4 = pack(st);
    int nb = 0;
    // checkpoints in registers four at a time, the next four already loading
    const uint4* L4 = reinterpret_cast<const uint4*>(ck + (size_t)g * SS_ES_K);
    const int nc = nck[g];
    uint4 c4 = nc > 0 ? L4[0] : z4, n4 = nc > 4 ? L4[1] : z4;
    int k = 0;
    while (st.p < end) {
      unsigned look; const unsigned e = lean_entry(im, d, st, look);
      if (st.z == 0) {
        if (k < nc) {
          const unsigned key = (unsigned)(st.p - sbase) << 3 | (unsigned)st.blk;
          unsigned ckv;
          for (;;) {
            const int r = k & 3;
            ckv = r == 0 ? c4.x : r == 1 ? c4.y : r == 2 ? c4.z : c4.w;
            if ((ckv & 8191u) >= key || k >= nc) break;
            ++k;
            if ((k & 3) == 0) { c4 = n4; n4 = k + 4 < nc ? L4[(k >> 2) + 1] : z4; }
          }
          if (k < nc && (ckv & 8191u) == key) {
#ifdef SS_HUFF_ES_DBG
            atomicAdd(&g_dbg[1], 1ull);
#endif
            const int idx = g * nph + (int)((ckv >> 13) & 7u);
            nb += es_cnt[idx] - (int)(ckv >> 16);
            st = unpack(es_end[idx]);
            break;
          }
        }
        ++nb;
      }
      lean_advance(st, e);
    }
#ifdef SS_HUFF_ES_DBG
    atomicAdd(&g_dbg[0], 1ull); atomicAdd(&g_dbg[2], (unsigned long long)(st.p - start4.x)); if (hop) atomicAdd(&g_dbg[3], 1ull);
#endif
    const int4 now = volatile_load(rec + g);
    if (now.x != start4.x || now.y != start4.y || now.z != start4.z || now.w != start4.w) return;
    counts[g] = nb;
    if (last) return;
    const int4 r = pack(st);
    const int4 old = volatile_load(rec + g + 1);
    if (r.x == old.x && r.y == old.y && r.z == old.z && r.w == old.w) return;
    volatile_store(rec + g + 1, r);
    dirty[g + 1] = 1;
    *flag = 1;
    if (hop >= SS_HUFF_HOPS) return;
    ++g; ++j;
  }
}
#endif

__global__ void k_copy_first(const SSHuffImage* imgs, int n, int4* a, int4* b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int4 z = make_int4(0, 0, 0, 0);
  int s0 = imgs[i].seg0;
  a[s0] = z; b[s0] = z;
}

#ifndef SS_SCAN_T
#define SS_SCAN_T 512   // threads per block of the per-image scans (k_scan, k_dc); 1024-thread blocks of the
                         // low-priority Huffman stream wait long for a free SM next to the inference (end to end 0.36 ms slower)
#endif
// Exclusive scan of counts within each image (one thread block per image); with dcsum (SS_HUFF_DCFOLD) also of
// the per-component DC difference sums, into dcstart.
__global__ void k_scan(const SSHuffImage* imgs, const int* counts, int* starts, const int4* dcsum = nullptr, int4* dcstart = nullptr) {
  const SSHuffImage& im = imgs[blockIdx.x];
  if (dcsum) {
    __shared__ int4 part4[1024];
    const int t = threadIdx.x, n = im.nseg, per = (n + 1023) / 1024;
    const int b = t * per, e = min(n, b + per);
    int4 sum = make_int4(0, 0, 0, 0);
    for (int k = b; k < e; ++k) { const int4 q = dcsum[im.seg0 + k]; sum.x += counts[im.seg0 + k]; sum.y += q.x; sum.z += q.y; sum.w += q.z; }
    part4[t] = sum;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
      const int4 x = t >= off ? part4[t - off] : make_int4(0, 0, 0, 0);
      __syncthreads();
      part4[t].x += x.x; part4[t].y += x.y; part4[t].z += x.z; part4[t].w += x.w;
      __syncthreads();
    }
    int4 run = make_int4(part4[t].x - sum.x, part4[t].y - sum.y, part4[t].z - sum.z, part4[t].w - sum.w);
    for (int k = b; k < e; ++k) {
      starts[im.seg0 + k] = run.x; dcstart[im.seg0 + k] = make_int4(run.y, run.z, run.w, 0);
      const int4 q = dcsum[im.seg0 + k];
      run.x += counts[im.seg0 + k]; run.y += q.x; run.z += q.y; run.w += q.z;
    }
    return;
  }
  __shared__ int part[SS_SCAN_T];
  int t = threadIdx.x, n = im.nseg, per = (n + SS_SCAN_T - 1) / SS_SCAN_T;
  int b = t * per, e = min(n, b + per), sum = 0;
  for (int k = b; k < e; ++k) sum += counts[im.seg0 + k];
  part[t] = sum;
  __syncthreads();
  for (int off = 1; off < SS_SCAN_T; off <<= 1) {
    int x = t >= off ? part[t - off] : 0;
    __syncthreads();
    part[t] += x;
    __syncthreads();
  }
  int run = part[t] - sum;
  for (int k = b; k < e; ++k) { starts[im.seg0 + k] = run; run += counts[im.seg0 + k]; }
}

__device__ __forceinline__ short* block_ptr(short* base, const SSHuffImage& im, int bi) {
  int mcols = im.width / 16, m = bi / 6, j = bi % 6, mr = m / mcols, mc = m % mcols;
  int yb = im.width / 8;
  size_t nY = (size_t)(im.width / 8) * (im.height / 8), nC = (size_t)(im.width / 16) * (im.height / 16);
  short* p = base + 256;
  if (j < 4) return p + ((size_t)(2 * mr + j / 2) * yb + 2 * mc + (j & 1)) * 64;
  if (j == 4) return p + (nY + (size_t)mr * mcols + mc) * 64;
  return p + (nY + nC + (size_t)mr * mcols + mc) * 64;
}

#ifndef SS_HUFF_FULLBLK
#define SS_HUFF_FULLBLK 0
#endif
#if SS_HUFF_LEAN
// SS_HUFF_FULLBLK: no clearing pass over the coefficient buffer and no scattered 2-byte stores. A block belongs to the
// segment whose decode reaches its DC symbol; that thread collects all 64 coefficients (zeros included) in a local
// buffer, decodes past its segment end until the block is complete, and stores the block as eight 16-byte writes.
// A thread that starts inside a block (a block of the previous segment) skips to the first DC symbol. Both threads
// follow the same decode path from the shared boundary state, so every coefficient is the one k_write would store.
// Blocks that no segment reaches (truncated data) are zeroed, as the cleared buffer left them.
__global__ void k_write_full(const SSHuffImage* imgs, const unsigned char* raw, size_t rstride, int n, int total,
                             const int4* rec, const int* starts, short* out, size_t stride) {
  __shared__ unsigned char zzs[64];
  if (threadIdx.x < 64) zzs[threadIdx.x] = (unsigned char)kZigzag[threadIdx.x];
  __syncthreads();
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= total) return;
  const int i = image_of(imgs, n, g);
  const SSHuffImage& im = imgs[i];
  const bool lastseg = g - im.seg0 == im.nseg - 1;
  const unsigned char* d = DATA(raw, rstride, i);
  St st = unpack(rec[g]);
  const long long end = lastseg ? im.nbits : unpack(rec[g + 1]).p;
  const int total_blocks = (im.width / 16) * (im.height / 16) * 6;
  short* base = out + (size_t)i * stride;
  int cur = starts[g] - 1;
  __align__(16) short buf[64];
  const uint4 z4 = make_uint4(0, 0, 0, 0);
  bool open = false;
  while (st.p < end || (open && st.z != 0 && st.p < im.nbits)) {
    unsigned look; const unsigned e = lean_entry(im, d, st, look);
    const int tot = (int)(e & 31), adv = (int)((e >> 5) & 127), s = (int)(e >> 12);
    if (st.z == 0) {
      if (open && cur >= 0 && cur < total_blocks) {
        uint4* dst = reinterpret_cast<uint4*>(block_ptr(base, im, cur));
#pragma unroll
        for (int q = 0; q < 8; ++q) dst[q] = reinterpret_cast<const uint4*>(buf)[q];
      }
      ++cur; open = true;
#pragma unroll
      for (int q = 0; q < 8; ++q) reinterpret_cast<uint4*>(buf)[q] = z4;
    }
    if (open) {
      const int zz = st.z + adv - 1;
      if (s && zz < 64) {
        const int len = tot - s;
        const unsigned v = (len + s <= 32) ? ((look << len) >> (32 - s)) : (peek32(d, 0, st.p + len) >> (32 - s));
        buf[zzs[zz]] = (short)extend(v, s);
      }
    }
    lean_advance(st, e);
  }
  if (open && cur >= 0 && cur < total_blocks) {
    uint4* dst = reinterpret_cast<uint4*>(block_ptr(base, im, cur));
#pragma unroll
    for (int q = 0; q < 8; ++q) dst[q] = reinterpret_cast<const uint4*>(buf)[q];
  }
  if (lastseg)
    for (int b = max(cur + 1, 0); b < total_blocks; ++b) {
      uint4* dst = reinterpret_cast<uint4*>(block_ptr(base, im, b));
#pragma unroll
      for (int q = 0; q < 8; ++q) dst[q] = z4;
    }
}
#endif

// Decode again and write coefficients (DC as differences) into zero-initialised payloads.
__global__ void k_write(const SSHuffImage* imgs, const unsigned char* raw, size_t rstride, int n, int total,
                        const int4* rec, const int* starts, short* out, size_t stride, int nostore = 0,
                        const int4* dcstart = nullptr, int4* dcseg = nullptr) {
  unsigned acc = 0;
  // de-zigzag through shared memory: threads of a warp index the table at different positions,
  // which the constant cache would serialise
  __shared__ unsigned char zzs[64];
  if (threadIdx.x < 64) zzs[threadIdx.x] = (unsigned char)kZigzag[threadIdx.x];
  __syncthreads();
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= total) return;
  int i = image_of(imgs, n, g);
  const SSHuffImage& im = imgs[i];
  int j = g - im.seg0;
  const unsigned char* d = DATA(raw, rstride, i);
  long long nbytes = (im.nbits + 7) >> 3;
  St st = unpack(rec[g]);
  long long end = j == im.nseg - 1 ? im.nbits : unpack(rec[g + 1]).p;
  int total_blocks = (im.width / 16) * (im.height / 16) * 6;
  short* base = out + (size_t)i * stride;
  int cur = starts[g] - 1;  // most recently started block
  short* blk = (st.z > 0 && cur >= 0 && cur < total_blocks) ? block_ptr(base, im, cur) : nullptr;
#if SS_HUFF_LEAN
  // with dcstart (SS_HUFF_DCFOLD=1): absolute DC values from this segment's predictors; with dcseg
  // (SS_HUFF_DCFOLD=2): DC values relative to the segment start, and the segment's totals into dcseg[g]
  // (k_dcfix adds the earlier segments' totals afterwards). k_dc is not run in either case.
  const bool fold = dcstart != nullptr || dcseg != nullptr;
  int4 pred = dcstart ? dcstart[g] : make_int4(0, 0, 0, 0);
  while (st.p < end) {
    unsigned look; const unsigned e = lean_entry(im, d, st, look);
    const int tot = (int)(e & 31), adv = (int)((e >> 5) & 127), s = (int)(e >> 12);
    const bool isdc = st.z == 0;
    if (isdc) { ++cur; blk = cur < total_blocks ? block_ptr(base, im, cur) : nullptr; }
    if (isdc && fold) {
      const int dv = dc_diff(d, st.p, e, look);
      int dcv;
      if (st.blk < 4) dcv = (pred.x += dv); else if (st.blk == 4) dcv = (pred.y += dv); else dcv = (pred.z += dv);
      if (blk) blk[0] = (short)dcv;
      lean_advance(st, e);
      continue;
    }
    const int zz = st.z + adv - 1;                 // DC: 0; AC value: position after the zero run
    if (s && zz < 64 && blk) {
      const int len = tot - s;
      // code and value bits fit in the 32 lookahead bits except for 16-bit codes with long values
      const unsigned v = (len + s <= 32) ? ((look << len) >> (32 - s)) : (peek32(d, 0, st.p + len) >> (32 - s));
      if (nostore) acc = acc * 31u + (unsigned)extend(v, s) + zzs[zz]; else blk[zzs[zz]] = (short)extend(v, s);
    }
    lean_advance(st, e);
  }
  if (nostore && acc == 0x9e3779b9u) out[0] = 1;   // keeps the decode (diagnostics only)
  if (dcseg) dcseg[g] = pred;
  (void)nbytes;
#else
  int zz, s; unsigned v; bool started;
  while (st.p < end) {
    step(im, d, nbytes, st, zz, s, v, started);
    if (started) { ++cur; blk = cur < total_blocks ? block_ptr(base, im, cur) : nullptr; }
    if (zz >= 0 && blk) blk[zzs[zz]] = (short)extend(v, s);
  }
#endif
}

// SS_HUFF_DCFOLD=2: exclusive prefix of the segments' DC totals within each image (one thread block per image)
__global__ void k_dcscan(const SSHuffImage* imgs, const int4* dcseg, int4* dcpre) {
  const SSHuffImage& im = imgs[blockIdx.x];
  __shared__ int4 part[1024];
  const int t = threadIdx.x, n = im.nseg, per = (n + 1023) / 1024, b = t * per, e = min(n, b + per);
  int4 sum = make_int4(0, 0, 0, 0);
  for (int k = b; k < e; ++k) { const int4 q = dcseg[im.seg0 + k]; sum.x += q.x; sum.y += q.y; sum.z += q.z; }
  part[t] = sum;
  __syncthreads();
  for (int off = 1; off < 1024; off <<= 1) {
    const int4 x = t >= off ? part[t - off] : make_int4(0, 0, 0, 0);
    __syncthreads();
    part[t].x += x.x; part[t].y += x.y; part[t].z += x.z;
    __syncthreads();
  }
  int4 run = make_int4(part[t].x - sum.x, part[t].y - sum.y, part[t].z - sum.z, 0);
  for (int k = b; k < e; ++k) { dcpre[im.seg0 + k] = run; const int4 q = dcseg[im.seg0 + k]; run.x += q.x; run.y += q.y; run.z += q.z; }
}
// SS_HUFF_DCFOLD=2: one thread per segment adds the earlier segments' DC totals to the blocks that start in it
// (int16 wrap-around, so the result equals k_dc's int running sum cast to int16)
__global__ void k_dcfix(const SSHuffImage* imgs, int n, int total, const int* starts, const int* counts, const int4* dcpre,
                        short* out, size_t stride) {
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= total) return;
  const int i = image_of(imgs, n, g);
  const SSHuffImage& im = imgs[i];
  const int4 pre = dcpre[g];
  if (pre.x == 0 && pre.y == 0 && pre.z == 0) return;
  const int total_blocks = (im.width / 16) * (im.height / 16) * 6;
  short* base = out + (size_t)i * stride;
  const int b0 = starts[g], b1 = min(b0 + counts[g], total_blocks);
  for (int bi = b0; bi < b1; ++bi) {
    const int j = bi % 6;
    short* p = block_ptr(base, im, bi);
    p[0] = (short)(p[0] + (j < 4 ? pre.x : j == 4 ? pre.y : pre.z));
  }
}

// DC prediction: cumulative sum of DC differences per component in decode order.
__global__ void k_dc(const SSHuffImage* imgs, short* out, size_t stride) {
  int i = blockIdx.x, comp = blockIdx.y;
  const SSHuffImage& im = imgs[i];
  short* base = out + (size_t)i * stride;
  int nM = (im.width / 16) * (im.height / 16), n = comp == 0 ? 4 * nM : nM;
  __shared__ int part[SS_SCAN_T];
  int t = threadIdx.x, per = (n + SS_SCAN_T - 1) / SS_SCAN_T, b = t * per, e = min(n, b + per), sum = 0;
  auto bi_of = [&](int k) { return comp == 0 ? (k / 4) * 6 + (k % 4) : k * 6 + 3 + comp; };
  for (int k = b; k < e; ++k) sum += block_ptr(base, im, bi_of(k))[0];
  part[t] = sum;
  __syncthreads();
  for (int off = 1; off < SS_SCAN_T; off <<= 1) {
    int x = t >= off ? part[t - off] : 0;
    __syncthreads();
    part[t] += x;
    __syncthreads();
  }
  int run = part[t] - sum;
  for (int k = b; k < e; ++k) { short* p = block_ptr(base, im, bi_of(k)); run += p[0]; p[0] = (short)run; }
}

__global__ void k_header(const SSHuffImage* imgs, int n, short* out, size_t stride) {
  int i = blockIdx.x;
  if (i >= n) return;
  const SSHuffImage& imi = imgs[i];
  short* h = out + (size_t)i * stride;
  for (int k = threadIdx.x; k < 256; k += blockDim.x) {
    short v = 0;
    if (k == 0) v = 0x5343; else if (k == 1) v = (short)imi.width; else if (k == 2) v = (short)imi.height;
    else if (k >= 64) v = imi.quant[k - 64];
    h[k] = v;
  }
}

}  // namespace

void ss_huff_alloc(SSHuffWork* w, int max_segments) {
  w->max_segments = max_segments;
  auto ck = [](cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error("ss_huff_alloc"); };
  ck(cudaMalloc((void**)&w->rec_a, max_segments * sizeof(int4)));
  ck(cudaMalloc((void**)&w->rec_b, max_segments * sizeof(int4)));
  ck(cudaMalloc((void**)&w->dirty_a, max_segments));
  ck(cudaMalloc((void**)&w->dirty_b, max_segments));
  ck(cudaMalloc((void**)&w->counts, max_segments * sizeof(int)));
  ck(cudaMalloc((void**)&w->starts, max_segments * sizeof(int)));
  ck(cudaMalloc((void**)&w->flag, sizeof(int)));
  {  // one registered page instead of cudaHostAlloc: that call makes CUDA create a 2 MB pinned pool, which costs
     // time when the address space is torn down at exit (see patch_pinexit.py)
    void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) throw std::runtime_error("flag page");
    std::memset(page, 0, 4096);
    ck(cudaHostRegister(page, 4096, cudaHostRegisterDefault));
    w->flag_host = static_cast<int*>(page);
  }
  ck(cudaMalloc((void**)&w->dcsum, max_segments * sizeof(int4)));
  ck(cudaMalloc((void**)&w->dcstart, max_segments * sizeof(int4)));
#if SS_HUFF_ES && SS_HUFF_LEAN
  ck(cudaMalloc((void**)&w->es_l1, (size_t)max_segments * 6 * SS_ES_K1 * sizeof(unsigned)));
  ck(cudaMalloc((void**)&w->es_n1, (size_t)max_segments * 6));
  ck(cudaMalloc((void**)&w->es_ck, (size_t)max_segments * SS_ES_K * sizeof(unsigned)));
  ck(cudaMalloc((void**)&w->es_n, max_segments));
  ck(cudaMalloc((void**)&w->es_end, (size_t)max_segments * 6 * sizeof(int4)));
  ck(cudaMalloc((void**)&w->es_cnt, (size_t)max_segments * 6 * sizeof(int)));
#endif
}

#ifndef SS_WRITE_T
#define SS_WRITE_T 256   // k_write block size (128: 0.24 ms slower end to end, 22 alternating rounds)
#endif
#ifndef SS_HUFF_SYNC_T
#define SS_HUFF_SYNC_T 128
#endif
void ss_huff_launch(const SSHuffImage* imgs, const unsigned char* raw, size_t rstride, int n, int total, short* out,
                    size_t ostride, SSHuffWork* w, int passes, cudaStream_t st) {
  const int T = 128, G = (total + T - 1) / T;
#ifdef SS_HUFF_DIAG
  // diagnostics only (wrong output): SS_HUFF_DIAG bits skip 1 = buffer clearing, 2 = coefficient writing,
  // 4 = synchronisation passes after the first, 8 = the first pass too, 16 = DC prediction, 32 = coefficient stores only
  static const int diag = std::getenv("SS_HUFF_DIAG") ? std::atoi(std::getenv("SS_HUFF_DIAG")) : 0;
#else
  const int diag = 0;
#endif
  const bool fullblk = SS_HUFF_FULLBLK && SS_HUFF_LEAN && SS_HUFF_DCFOLD == 0;
  if (!(diag & 1) && !(fullblk && total > 0)) cudaMemsetAsync(out, 0, (size_t)n * ostride * sizeof(short), st);
  k_copy_first<<<(n + 127) / 128, 128, 0, st>>>(imgs, n, w->rec_a, w->rec_b);
  int4* cur = w->rec_a;
  if (total > 0) {
    for (int k = 0; k < passes; ++k) {
      if (k == passes - 1) cudaMemsetAsync(w->flag, 0, sizeof(int), st);
      if ((k == 0 && (diag & 8)) || (k > 0 && (diag & 4))) continue;
      k_sync<<<(total + SS_HUFF_SYNC_T - 1) / SS_HUFF_SYNC_T, SS_HUFF_SYNC_T, 0, st>>>(imgs, raw, rstride, n, total, cur, w->dirty_a, w->flag, k == 0, w->counts, w->dcsum);
    }
    if (diag & 12) cudaMemsetAsync(w->flag, 0, sizeof(int), st);
  } else {
    cudaMemsetAsync(w->flag, 0, sizeof(int), st);
  }
  cudaMemcpyAsync(w->flag_host, w->flag, sizeof(int), cudaMemcpyDeviceToHost, st);
  if (total > 0) {
#if SS_HUFF_LEAN && SS_HUFF_DCFOLD == 1
    k_scan<<<n, 1024, 0, st>>>(imgs, w->counts, w->starts, w->dcsum, w->dcstart);
    if (!(diag & 2)) k_write<<<G, T, 0, st>>>(imgs, raw, rstride, n, total, cur, w->starts, out, ostride, (diag & 32) ? 1 : 0, w->dcstart);
#elif SS_HUFF_LEAN && SS_HUFF_DCFOLD == 2
    k_scan<<<n, SS_SCAN_T, 0, st>>>(imgs, w->counts, w->starts);
    if (!(diag & 2)) k_write<<<G, T, 0, st>>>(imgs, raw, rstride, n, total, cur, w->starts, out, ostride, (diag & 32) ? 1 : 0, nullptr, w->dcsum);
    k_dcscan<<<n, 1024, 0, st>>>(imgs, w->dcsum, w->dcstart);
    k_dcfix<<<G, T, 0, st>>>(imgs, n, total, w->starts, w->counts, w->dcstart, out, ostride);
#else
    k_scan<<<n, SS_SCAN_T, 0, st>>>(imgs, w->counts, w->starts);
#if SS_HUFF_FULLBLK && SS_HUFF_LEAN
    if (fullblk) k_write_full<<<(total + SS_WRITE_T - 1) / SS_WRITE_T, SS_WRITE_T, 0, st>>>(imgs, raw, rstride, n, total, cur, w->starts, out, ostride);
    else
#endif
    if (!(diag & 2)) k_write<<<(total + SS_WRITE_T - 1) / SS_WRITE_T, SS_WRITE_T, 0, st>>>(imgs, raw, rstride, n, total, cur, w->starts, out, ostride, (diag & 32) ? 1 : 0);
    if (!(diag & 16)) k_dc<<<dim3(n, 3), SS_SCAN_T, 0, st>>>(imgs, out, ostride);
#endif
  }
  k_header<<<n, 256, 0, st>>>(imgs, n, out, ostride);
}

void ss_huff_launch_mp(const SSHuffImage* imgs, const unsigned char* raw, size_t rstride, int n, int total, short* out,
                       size_t ostride, SSHuffWork* w, int passes, int nph, cudaStream_t st) {
#if SS_HUFF_ES && SS_HUFF_LEAN
  if (nph < 1 || nph > 6 || total <= 0 || passes < 2 || !w->es_l1) { ss_huff_launch(imgs, raw, rstride, n, total, out, ostride, w, passes, st); return; }
  const int T = 128, G = (total + T - 1) / T;
  cudaMemsetAsync(out, 0, (size_t)n * ostride * sizeof(short), st);
  k_copy_first<<<(n + 127) / 128, 128, 0, st>>>(imgs, n, w->rec_a, w->rec_b);
  k_sync1_mp<<<(total * nph + T - 1) / T, T, 0, st>>>(imgs, raw, rstride, n, total, nph, w->rec_a, w->dirty_a, w->flag, w->counts,
                                                     w->es_l1, w->es_n1, w->es_end, w->es_cnt);
  k_merge<<<G, T, 0, st>>>(total, nph, w->es_l1, w->es_n1, w->es_ck, w->es_n);
  for (int k = 1; k < passes; ++k) {
    if (k == passes - 1) cudaMemsetAsync(w->flag, 0, sizeof(int), st);
    k_sync_es<<<G, T, 0, st>>>(imgs, raw, rstride, n, total, nph, w->rec_a, w->dirty_a, w->flag, w->counts,
                               w->es_ck, w->es_n, w->es_end, w->es_cnt);
#ifdef SS_HUFF_ES_DBG
    k_dbg<<<1, 1, 0, st>>>(k + 1);
#endif
  }
  cudaMemcpyAsync(w->flag_host, w->flag, sizeof(int), cudaMemcpyDeviceToHost, st);
  k_scan<<<n, SS_SCAN_T, 0, st>>>(imgs, w->counts, w->starts);
  k_write<<<G, T, 0, st>>>(imgs, raw, rstride, n, total, w->rec_a, w->starts, out, ostride);
  k_dc<<<dim3(n, 3), SS_SCAN_T, 0, st>>>(imgs, out, ostride);
  k_header<<<n, 256, 0, st>>>(imgs, n, out, ostride);
#else
  (void)nph;
  ss_huff_launch(imgs, raw, rstride, n, total, out, ostride, w, passes, st);
#endif
}

void ss_huff_launch_presync(const SSHuffImage* imgs, const unsigned char* raw, size_t rstride, int n, int total, short* out,
                            size_t ostride, SSHuffWork* w, const int* rec, const int* starts, cudaStream_t st) {
  const int T = 128, G = (total + T - 1) / T;
  cudaMemsetAsync(out, 0, (size_t)n * ostride * sizeof(short), st);
  cudaMemsetAsync(w->flag, 0, sizeof(int), st);
  cudaMemcpyAsync(w->flag_host, w->flag, sizeof(int), cudaMemcpyDeviceToHost, st);
  if (total > 0) {
    if (rec) {  // otherwise the caller has already queued the uploads into w->rec_a / w->starts on this stream
      cudaMemcpyAsync(w->rec_a, rec, (size_t)total * sizeof(int4), cudaMemcpyHostToDevice, st);
      cudaMemcpyAsync(w->starts, starts, (size_t)total * sizeof(int), cudaMemcpyHostToDevice, st);
    }
    k_write<<<G, T, 0, st>>>(imgs, raw, rstride, n, total, w->rec_a, w->starts, out, ostride);
    k_dc<<<dim3(n, 3), SS_SCAN_T, 0, st>>>(imgs, out, ostride);
  }
  k_header<<<n, 256, 0, st>>>(imgs, n, out, ostride);
}

// ---------------------------------------------------------------- CPU synchronisation
// Fast CPU synchronisation: the AC symbols of up to four images are advanced in one interleaved loop;
// block ends (DC symbol of the next block) and segment boundaries are handled per chain in a rare path.
namespace syncfast {
struct Tabs {             // combined lookups: 9 lookahead bits -> bits consumed | z advance << 8, 0 = long code
  unsigned short ac[2][512], dc[2][512];   // [0] luma, [1] chroma
  const SSHuffTable* fac[2]; const SSHuffTable* fdc[2];
};
inline void build(const SSHuffImage* im, Tabs* T) {
  for (int c = 0; c < 2; ++c) {
    const SSHuffTable& a = im->tab[im->ac[c]]; const SSHuffTable& d = im->tab[im->dc[c]];
    T->fac[c] = &a; T->fdc[c] = &d;
    for (int x = 0; x < 512; ++x) {
      unsigned short e = a.lut[x]; int len = e >> 8, sym = e & 255, s = sym & 15, r = sym >> 4;
      T->ac[c][x] = e ? (unsigned short)((len + s) | ((s ? r + 1 : (r == 15 ? 16 : 64)) << 8)) : 0;
      e = d.lut[x]; len = e >> 8; sym = e & 255;
      T->dc[c][x] = e ? (unsigned short)(len + (sym & 15)) : 0;
    }
  }
}
inline __attribute__((always_inline)) unsigned peek9(const unsigned char* d, long long p, unsigned* look32) {
  unsigned long long v; std::memcpy(&v, d + (p >> 3), 8);
  v = __builtin_bswap64(v) << (p & 7);
  *look32 = (unsigned)(v >> 32);
  return (unsigned)(v >> 55);
}
__attribute__((noinline, cold)) unsigned slow_ac(const SSHuffTable* t, unsigned look) {
  int len = 16, sym = 0;
  for (int l = 10; l <= 16; ++l) { int code = (int)(look >> (32 - l)); if (t->maxcode[l] >= 0 && code <= t->maxcode[l]) { len = l; sym = t->val[(code + t->valoff[l]) & 255]; break; } }
  const int s = sym & 15, r = sym >> 4;
  return (unsigned)((len + s) | ((s ? r + 1 : (r == 15 ? 16 : 64)) << 8));
}
__attribute__((noinline, cold)) unsigned slow_dc(const SSHuffTable* t, unsigned look) {
  int len = 16, sym = 0;
  for (int l = 10; l <= 16; ++l) { int code = (int)(look >> (32 - l)); if (t->maxcode[l] >= 0 && code <= t->maxcode[l]) { len = l; sym = t->val[(code + t->valoff[l]) & 255]; break; } }
  return (unsigned)(len + (sym & 15));
}
struct Chain {
  const unsigned char* d; const Tabs* T; int* rec; int* starts;
  long long p, end, nbits; const unsigned short* tp; int zr, blk, run, j, nseg; bool live;
};
inline void record(Chain& c) {   // state at the start of segment c.j
  int* r = c.rec + 4 * c.j;
  r[0] = (int)(c.p & 0xffffffff); r[1] = (int)(c.p >> 32); r[2] = c.blk; r[3] = c.zr + 64 == 64 ? 0 : c.zr + 64;
  c.starts[c.j] = c.run;
  c.end = c.j == c.nseg - 1 ? c.nbits : (long long)(c.j + 1) * SS_HUFF_SEG_BITS;
}
// Rare path. Called when the block ended (zr >= 0) and / or the position reached the segment end.
// Returns false when the image is finished. On return the chain is inside a block (zr < 0) and p < end.
inline bool edge(Chain& c) {
  for (;;) {
    if (c.zr >= 0) {                       // block ended: the next symbol is the DC of the next block
      c.blk = c.blk == 5 ? 0 : c.blk + 1; c.zr = 0;   // zr == 0 marks "z = 0" for record()
      while (c.p >= c.end) { if (++c.j >= c.nseg) return false; c.zr = -64; record(c); c.zr = 0; }
      const int cls = c.blk >= 4;
      unsigned look; const unsigned i9 = peek9(c.d, c.p, &look);
      unsigned e = c.T->dc[cls][i9];
      if (__builtin_expect(e == 0, 0)) e = slow_dc(c.T->fdc[cls], look);
      c.p += e; ++c.run; c.zr = -63; c.tp = c.T->ac[cls];
    }
    if (c.p < c.end) return true;
    if (++c.j >= c.nseg) return false;
    record(c);
    if (c.zr < 0) return true;             // (cannot happen here; kept for symmetry)
  }
}
inline void init(Chain& c, const SSHuffImage* im, const Tabs* T, const unsigned char* d, int* rec, int* starts) {
  c.d = d; c.T = T; c.rec = rec; c.starts = starts; c.p = 0; c.nbits = im->nbits; c.blk = 5; c.run = 0; c.j = 0; c.nseg = im->nseg;
  c.tp = T->ac[0]; c.live = false;
  if (c.nseg <= 0) return;
  // segment 0 starts at (0, block 0, z 0): written directly, then the first DC is taken by edge()
  c.rec[0] = 0; c.rec[1] = 0; c.rec[2] = 0; c.rec[3] = 0; c.starts[0] = 0;
  c.end = c.nseg == 1 ? c.nbits : (long long)SS_HUFF_SEG_BITS;
  c.zr = 0;                                  // "block ended" with blk = 5 -> block 0
  c.live = c.nbits > 0 && edge(c);
}
#define SS_SF_STEP(P, ZR, TP, C)                                        \
  {                                                                      \
    unsigned look_; const unsigned i_ = peek9((C).d, (P), &look_);       \
    unsigned e_ = (TP)[i_];                                              \
    if (__builtin_expect(e_ == 0, 0)) e_ = slow_ac((C).T->fac[(C).blk >= 4], look_); \
    (P) += e_ & 255; (ZR) += (int)(e_ >> 8);                             \
  }
#define SS_SF_EDGE(K, P, ZR, TP, E)                                      \
  if (__builtin_expect(((ZR) >= 0) | ((P) >= (E)), 0)) {                 \
    c[K].p = (P); c[K].zr = (ZR);                                        \
    if (!edge(c[K])) { c[K].live = false; goto finished; }               \
    (P) = c[K].p; (ZR) = c[K].zr; (TP) = c[K].tp; (E) = c[K].end;        \
  }
inline void run_one(Chain& k) {
  long long p = k.p, e = k.end; int zr = k.zr; const unsigned short* tp = k.tp;
  for (;;) {
    SS_SF_STEP(p, zr, tp, k)
    if (__builtin_expect((zr >= 0) | (p >= e), 0)) {
      k.p = p; k.zr = zr;
      if (!edge(k)) { k.live = false; return; }
      p = k.p; zr = k.zr; tp = k.tp; e = k.end;
    }
  }
}
inline void run_old(Chain* c, int n) {
  while (n == 4) {
    {
      long long p0 = c[0].p, p1 = c[1].p, p2 = c[2].p, p3 = c[3].p, e0 = c[0].end, e1 = c[1].end, e2 = c[2].end, e3 = c[3].end;
      int z0 = c[0].zr, z1 = c[1].zr, z2 = c[2].zr, z3 = c[3].zr;
      const unsigned short *t0 = c[0].tp, *t1 = c[1].tp, *t2 = c[2].tp, *t3 = c[3].tp;
      for (;;) {
        SS_SF_STEP(p0, z0, t0, c[0]) SS_SF_STEP(p1, z1, t1, c[1]) SS_SF_STEP(p2, z2, t2, c[2]) SS_SF_STEP(p3, z3, t3, c[3])
        SS_SF_EDGE(0, p0, z0, t0, e0) SS_SF_EDGE(1, p1, z1, t1, e1) SS_SF_EDGE(2, p2, z2, t2, e2) SS_SF_EDGE(3, p3, z3, t3, e3)
        continue;
      finished:
        // one chain ended inside its edge handler; chains after it in this round have not been checked yet
        c[0].p = p0; c[0].zr = z0; c[1].p = p1; c[1].zr = z1; c[2].p = p2; c[2].zr = z2; c[3].p = p3; c[3].zr = z3;
        break;
      }
    }
    // re-validate every live chain (a later chain of the round may be at a block end / segment end), drop finished ones
    int m = 0;
    for (int i = 0; i < 4; ++i) {
      if (!c[i].live) continue;
      if ((c[i].zr >= 0 || c[i].p >= c[i].end) && !edge(c[i])) { c[i].live = false; continue; }
      c[m++] = c[i];
    }
    n = m;
  }
  for (int i = 0; i < n; ++i) if (c[i].live) run_one(c[i]);
}
// 4 / 3 / 2 interleaved chains until one of them ends (its live flag cleared); the other chains' positions are
// stored and may sit at a block or segment end, which the caller checks (as run_old does after its 4-way loop).
#define SS_SF_LOAD(K) long long p##K = c[K].p, e##K = c[K].end; int z##K = c[K].zr; const unsigned short* t##K = c[K].tp;
#define SS_SF_SAVE(K) c[K].p = p##K; c[K].zr = z##K;
inline void run4(Chain* c) {
  SS_SF_LOAD(0) SS_SF_LOAD(1) SS_SF_LOAD(2) SS_SF_LOAD(3)
  for (;;) {
    SS_SF_STEP(p0, z0, t0, c[0]) SS_SF_STEP(p1, z1, t1, c[1]) SS_SF_STEP(p2, z2, t2, c[2]) SS_SF_STEP(p3, z3, t3, c[3])
    SS_SF_EDGE(0, p0, z0, t0, e0) SS_SF_EDGE(1, p1, z1, t1, e1) SS_SF_EDGE(2, p2, z2, t2, e2) SS_SF_EDGE(3, p3, z3, t3, e3)
    continue;
  finished:
    SS_SF_SAVE(0) SS_SF_SAVE(1) SS_SF_SAVE(2) SS_SF_SAVE(3)
    return;
  }
}
inline void run3(Chain* c) {
  SS_SF_LOAD(0) SS_SF_LOAD(1) SS_SF_LOAD(2)
  for (;;) {
    SS_SF_STEP(p0, z0, t0, c[0]) SS_SF_STEP(p1, z1, t1, c[1]) SS_SF_STEP(p2, z2, t2, c[2])
    SS_SF_EDGE(0, p0, z0, t0, e0) SS_SF_EDGE(1, p1, z1, t1, e1) SS_SF_EDGE(2, p2, z2, t2, e2)
    continue;
  finished:
    SS_SF_SAVE(0) SS_SF_SAVE(1) SS_SF_SAVE(2)
    return;
  }
}
inline void run2(Chain* c) {
  SS_SF_LOAD(0) SS_SF_LOAD(1)
  for (;;) {
    SS_SF_STEP(p0, z0, t0, c[0]) SS_SF_STEP(p1, z1, t1, c[1])
    SS_SF_EDGE(0, p0, z0, t0, e0) SS_SF_EDGE(1, p1, z1, t1, e1)
    continue;
  finished:
    SS_SF_SAVE(0) SS_SF_SAVE(1)
    return;
  }
}
// All chains of one call, 4 at a time: a chain that ends is replaced by the next pending one, so the walk never
// falls back to one chain at a time while images are left (run_old finished the last 1-3 chains of a group of four
// one by one). Each chain's symbols are decoded exactly as before; only the interleaving changes.
inline void run(Chain* all, int total) {
  Chain c[4]; int n = 0, next = 0;
  for (;;) {
    while (n < 4 && next < total) { if (all[next].live) c[n++] = all[next]; ++next; }
    if (n == 0) return;
    if (n == 4) run4(c); else if (n == 3) run3(c); else if (n == 2) run2(c); else { run_one(c[0]); c[0].live = false; }
    int m = 0;
    for (int i = 0; i < n; ++i) {
      if (!c[i].live) continue;
      if ((c[i].zr >= 0 || c[i].p >= c[i].end) && !edge(c[i])) { c[i].live = false; continue; }
      c[m++] = c[i];
    }
    n = m;
  }
}
}  // namespace syncfast

void ss_huff_cpu_sync_multi(int count, const SSHuffImage* const* info, const unsigned char* const* ent, int* const* rec, int* const* starts) {
  syncfast::Chain c[SS_HUFF_SYNC_WAYS]; syncfast::Tabs T[SS_HUFF_SYNC_WAYS];
  int n = 0;
  for (int i = 0; i < count && i < SS_HUFF_SYNC_WAYS; ++i) {
    syncfast::build(info[i], &T[n]);
    syncfast::init(c[n], info[i], &T[n], ent[i], rec[i], starts[i]);
    if (c[n].live) ++n;
  }
  syncfast::run(c, n);
}
void ss_huff_cpu_sync_multi_old(int count, const SSHuffImage* const* info, const unsigned char* const* ent, int* const* rec, int* const* starts) {
  syncfast::Chain c[SS_HUFF_SYNC_WAYS]; syncfast::Tabs T[SS_HUFF_SYNC_WAYS];
  int n = 0;
  for (int i = 0; i < count && i < SS_HUFF_SYNC_WAYS; ++i) {
    syncfast::build(info[i], &T[n]);
    syncfast::init(c[n], info[i], &T[n], ent[i], rec[i], starts[i]);
    if (c[n].live) ++n;
  }
  syncfast::run_old(c, n);
}
void ss_huff_cpu_sync(const SSHuffImage* im, const unsigned char* d, int* rec, int* starts) {
  const SSHuffImage* ii[1] = {im}; const unsigned char* ee[1] = {d}; int* rr[1] = {rec}; int* ss[1] = {starts};
  ss_huff_cpu_sync_multi(1, ii, ee, rr, ss);
}

// ---------------------------------------------------------------- CPU marker parsing
static void build_table(const unsigned char* bits, const unsigned char* vals, int nvals, SSHuffTable* t) {
  int code = 0, k = 0;
  for (int l = 1; l <= 16; ++l) {
    int cnt = bits[l - 1];
    if (cnt) { t->valoff[l] = k - code; t->maxcode[l] = code + cnt - 1; }
    else { t->valoff[l] = 0; t->maxcode[l] = -1; }
    k += cnt; code = (code + cnt) << 1;
  }
  t->maxcode[0] = t->maxcode[17] = -1;
  std::memset(t->val, 0, sizeof(t->val));
  std::memcpy(t->val, vals, nvals > 256 ? 256 : nvals);
  std::memset(t->lut, 0, sizeof(t->lut));
  for (int l = 1; l <= 9; ++l) {
    if (t->maxcode[l] < 0) continue;
    int first = t->maxcode[l] - bits[l - 1] + 1;
    for (int code = first; code <= t->maxcode[l]; ++code) {
      int sym = t->val[(code + t->valoff[l]) & 255];
      int lo = code << (9 - l), hi = (code + 1) << (9 - l);
      for (int x = lo; x < hi; ++x) t->lut[x] = (unsigned short)((l << 8) | sym);
    }
  }
}

size_t ss_huff_entropy_bytes(const SSHuffImage* im) {
  return (((size_t)(im->nbits / 8) + 3) & ~size_t(3)) + 8;
}

int ss_huff_prepare(const unsigned char* b, size_t n, SSHuffImage* im, unsigned char* ent, size_t cap_total) {
  if (cap_total < 64) return 1;
  size_t cap = cap_total - 16;
  static const int zz[64] = {0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48,
                             41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
                             30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
  if (n < 4 || b[0] != 0xFF || b[1] != 0xD8) return -1;
  unsigned short qt[4][64]; int have_q[4] = {0, 0, 0, 0};
  SSHuffTable dc[4], ac[4]; int have_dc[4] = {0}, have_ac[4] = {0};
  int comp_id[3] = {0}, comp_q[3] = {0}, w = 0, h = 0;
  size_t i = 2; bool sof = false;
  while (i + 4 <= n) {
    if (b[i] != 0xFF) return -1;
    int m = b[i + 1];
    if (m == 0xFF) { ++i; continue; }
    size_t L = (size_t(b[i + 2]) << 8) | b[i + 3];
    const unsigned char* p = b + i + 4;
    size_t len = L - 2;
    if (i + 2 + L > n) return -1;
    if (m == 0xDB) {
      size_t k = 0;
      while (k < len) {
        int pq = p[k] >> 4, tq = p[k] & 15; ++k;
        if (pq != 0 || tq > 3) return 1;
        for (int t = 0; t < 64; ++t) qt[tq][zz[t]] = p[k + t];
        have_q[tq] = 1; k += 64;
      }
    } else if (m == 0xC0) {
      if (p[0] != 8 || p[5] != 3) return 1;
      h = (p[1] << 8) | p[2]; w = (p[3] << 8) | p[4];
      for (int c = 0; c < 3; ++c) {
        comp_id[c] = p[6 + 3 * c];
        int hv = p[7 + 3 * c]; comp_q[c] = p[8 + 3 * c];
        if ((c == 0 && hv != 0x22) || (c > 0 && hv != 0x11)) return 1;
      }
      sof = true;
    } else if (m == 0xC4) {
      size_t k = 0;
      while (k < len) {
        int tc = p[k] >> 4, th = p[k] & 15; ++k;
        if (th > 3) return 1;
        int cnt = 0; for (int t = 0; t < 16; ++t) cnt += p[k + t];
        build_table(p + k, p + k + 16, cnt, tc == 0 ? &dc[th] : &ac[th]);
        (tc == 0 ? have_dc : have_ac)[th] = 1;
        k += 16 + cnt;
      }
    } else if (m == 0xDD) {
      if (((p[0] << 8) | p[1]) != 0) return 1;
    } else if ((m >= 0xC1 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC)) {
      return 1;  // progressive / arithmetic / other SOF
    } else if (m == 0xDA) {
      if (!sof || p[0] != 3 || (w % 16) || (h % 16)) return 1;
      for (int c = 0; c < 3; ++c) {
        int id = p[1 + 2 * c], tt = p[2 + 2 * c], td = tt >> 4, ta = tt & 15;
        if (id != comp_id[c] || td > 1 || ta > 1 || !have_dc[td] || !have_ac[ta] || !have_q[comp_q[c]]) return 1;
        im->tab[td] = dc[td]; im->dc[c] = td;
        im->tab[2 + ta] = ac[ta]; im->ac[c] = 2 + ta;
        for (int t = 0; t < 64; ++t) im->quant[c * 64 + t] = (short)qt[comp_q[c]][t];
      }
      size_t ns = p[0];
      if (p[1 + 2 * ns] != 0 || p[2 + 2 * ns] != 63 || p[3 + 2 * ns] != 0) return 1;
      // unstuff the entropy-coded segment up to the next marker
      size_t k = i + 2 + L, o = 0;
      while (k < n) {
        const unsigned char* f = (const unsigned char*)std::memchr(b + k, 0xFF, n - k);
        size_t e = f ? size_t(f - b) : n;
        if (o + (e - k) + 1 > cap) return 1;
        std::memcpy(ent + o, b + k, e - k); o += e - k; k = e;
        if (!f) break;
        if (k + 1 < n && b[k + 1] == 0x00) { ent[o++] = 0xFF; k += 2; }
        else if (k + 1 < n && b[k + 1] >= 0xD0 && b[k + 1] <= 0xD7) return 1;  // restart marker
        else break;
      }
      size_t padded = ((o + 3) & ~size_t(3)) + 8;
      std::memset(ent + o, 0, padded - o);
      for (int cc = 0; cc < 3; ++cc)
        for (int kind = 0; kind < 2; ++kind) {   // 0 AC, 1 DC
          const SSHuffTable& t = im->tab[kind ? im->dc[cc] : im->ac[cc]];
          unsigned short* out = im->comb[cc * 2 + kind];
          for (int x = 0; x < 512; ++x) {
            const unsigned short e = t.lut[x];
            const int len = e >> 8, sym = e & 255, s = sym & 15, r = sym >> 4;
            const int adv = kind ? 1 : (s ? r + 1 : (r == 15 ? 16 : 64));
            out[x] = e ? (unsigned short)((len + s) | (adv << 5) | (s << 12)) : 0;
          }
        }
      im->width = w; im->height = h; im->nbits = (long long)o * 8; im->byte_off = 0;
      im->nseg = int((im->nbits + SS_HUFF_SEG_BITS - 1) / SS_HUFF_SEG_BITS); im->seg0 = 0;
      return 0;
    }
    i += 2 + L;
  }
  return -1;
}
