// Coefficient-input preprocessing for the C++ worker (images flagged already_chw == 2):
// exact libjpeg-turbo ISLOW dequantization + IDCT, h2v2 fancy upsampling, YCbCr->RGB, then PIL
// BILINEAR resize (horizontal pass, uint8 rounding, vertical pass, uint8 rounding) to SS_SIZE,
// written as CHW uint8 into the engine input. Bit-exact with PIL decode + torchvision Resize.
#include "ss_resize_variable.h"
#include "ss_coef.h"

#define CONST_BITS 13
#define PASS1_BITS 2
#define DESCALE(x, n) (((x) + (1LL << ((n) - 1))) >> (n))

#ifndef SS_IDCT_T
#define SS_IDCT_T 128
#endif
static __device__ __forceinline__ uint8_t range_limit(long long v) {
  int x = (int)(v & 1023);
  x = (x ^ 512) - 512;
  x += 128;
  return (uint8_t)min(max(x, 0), 255);
}

__global__ void ss_coef_idct(const uint8_t* const* inputs, const SSResizeInfo* info, uint8_t* yuv) {
  constexpr int S = SS_COEF_EDGE, nY = (S / 8) * (S / 8), nC = (S / 16) * (S / 16), per = nY + 2 * nC;
  long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= (long long)per * SS_BATCH) return;
  int b = (int)(gid / per), k = (int)(gid % per);
  if (info[b].already_chw != 2) return;
  const short* base = reinterpret_cast<const short*>(inputs[info[0].input_slot] + size_t(b) * SS_RAW_STRIDE);
  int comp, bw, idx;
  if (k < nY) { comp = 0; bw = S / 8; idx = k; }
  else if (k < nY + nC) { comp = 1; bw = S / 16; idx = k - nY; }
  else { comp = 2; bw = S / 16; idx = k - nY - nC; }
#ifndef SS_IDCT_VEC
#define SS_IDCT_VEC 1
#endif
#if SS_IDCT_VEC
  short in[64], q[64];
  {
    const uint4* src = reinterpret_cast<const uint4*>(base + 256 + (long long)k * 64);
    const uint4* qs = reinterpret_cast<const uint4*>(base + 64 + comp * 64);
#pragma unroll
    for (int v = 0; v < 8; ++v) { reinterpret_cast<uint4*>(in)[v] = src[v]; reinterpret_cast<uint4*>(q)[v] = __ldg(qs + v); }
  }
#else
  const short* q = base + 64 + comp * 64;
  const short* in = base + 256 + (long long)k * 64;
#endif
  int ws[64];
  for (int c = 0; c < 8; c++) {
    long long z1, z2, z3, z4, z5, t0, t1, t2, t3, t10, t11, t12, t13;
    z2 = (long long)in[16 + c] * q[16 + c]; z3 = (long long)in[48 + c] * q[48 + c];
    z1 = (z2 + z3) * 4433LL; t2 = z1 + z3 * (-15137LL); t3 = z1 + z2 * 6270LL;
    z2 = (long long)in[c] * q[c]; z3 = (long long)in[32 + c] * q[32 + c];
    t0 = (z2 + z3) << CONST_BITS; t1 = (z2 - z3) << CONST_BITS;
    t10 = t0 + t3; t13 = t0 - t3; t11 = t1 + t2; t12 = t1 - t2;
    t0 = (long long)in[56 + c] * q[56 + c]; t1 = (long long)in[40 + c] * q[40 + c];
    t2 = (long long)in[24 + c] * q[24 + c]; t3 = (long long)in[8 + c] * q[8 + c];
    z1 = t0 + t3; z2 = t1 + t2; z3 = t0 + t2; z4 = t1 + t3; z5 = (z3 + z4) * 9633LL;
    t0 *= 2446LL; t1 *= 16819LL; t2 *= 25172LL; t3 *= 12299LL;
    z1 *= -7373LL; z2 *= -20995LL; z3 *= -16069LL; z4 *= -3196LL;
    z3 += z5; z4 += z5; t0 += z1 + z3; t1 += z2 + z4; t2 += z2 + z3; t3 += z1 + z4;
    ws[c] = (int)DESCALE(t10 + t3, CONST_BITS - PASS1_BITS);
    ws[56 + c] = (int)DESCALE(t10 - t3, CONST_BITS - PASS1_BITS);
    ws[8 + c] = (int)DESCALE(t11 + t2, CONST_BITS - PASS1_BITS);
    ws[48 + c] = (int)DESCALE(t11 - t2, CONST_BITS - PASS1_BITS);
    ws[16 + c] = (int)DESCALE(t12 + t1, CONST_BITS - PASS1_BITS);
    ws[40 + c] = (int)DESCALE(t12 - t1, CONST_BITS - PASS1_BITS);
    ws[24 + c] = (int)DESCALE(t13 + t0, CONST_BITS - PASS1_BITS);
    ws[32 + c] = (int)DESCALE(t13 - t0, CONST_BITS - PASS1_BITS);
  }
  int pw = comp == 0 ? S : S / 2;
  uint8_t* plane = yuv + size_t(b) * SS_COEF_YUV + (comp == 0 ? 0 : size_t(S) * S + (comp - 1) * size_t(S / 2) * (S / 2));
  int by = idx / bw, bx = idx % bw;
  for (int r = 0; r < 8; r++) {
    const int* w = ws + r * 8;
    long long z1, z2, z3, z4, z5, t0, t1, t2, t3, t10, t11, t12, t13;
    z2 = w[2]; z3 = w[6];
    z1 = (z2 + z3) * 4433LL; t2 = z1 + z3 * (-15137LL); t3 = z1 + z2 * 6270LL;
    t0 = ((long long)w[0] + w[4]) << CONST_BITS; t1 = ((long long)w[0] - w[4]) << CONST_BITS;
    t10 = t0 + t3; t13 = t0 - t3; t11 = t1 + t2; t12 = t1 - t2;
    t0 = w[7]; t1 = w[5]; t2 = w[3]; t3 = w[1];
    z1 = t0 + t3; z2 = t1 + t2; z3 = t0 + t2; z4 = t1 + t3; z5 = (z3 + z4) * 9633LL;
    t0 *= 2446LL; t1 *= 16819LL; t2 *= 25172LL; t3 *= 12299LL;
    z1 *= -7373LL; z2 *= -20995LL; z3 *= -16069LL; z4 *= -3196LL;
    z3 += z5; z4 += z5; t0 += z1 + z3; t1 += z2 + z4; t2 += z2 + z3; t3 += z1 + z4;
    const int sh = CONST_BITS + PASS1_BITS + 3;
    uint8_t* o = plane + size_t(by * 8 + r) * pw + bx * 8;
#if SS_IDCT_VEC
    uchar4 lo4, hi4;
    lo4.x = range_limit(DESCALE(t10 + t3, sh)); hi4.w = range_limit(DESCALE(t10 - t3, sh));
    lo4.y = range_limit(DESCALE(t11 + t2, sh)); hi4.z = range_limit(DESCALE(t11 - t2, sh));
    lo4.z = range_limit(DESCALE(t12 + t1, sh)); hi4.y = range_limit(DESCALE(t12 - t1, sh));
    lo4.w = range_limit(DESCALE(t13 + t0, sh)); hi4.x = range_limit(DESCALE(t13 - t0, sh));
    uint2 pk; pk.x = *reinterpret_cast<unsigned*>(&lo4); pk.y = *reinterpret_cast<unsigned*>(&hi4);
    *reinterpret_cast<uint2*>(o) = pk;
#else
    o[0] = range_limit(DESCALE(t10 + t3, sh)); o[7] = range_limit(DESCALE(t10 - t3, sh));
    o[1] = range_limit(DESCALE(t11 + t2, sh)); o[6] = range_limit(DESCALE(t11 - t2, sh));
    o[2] = range_limit(DESCALE(t12 + t1, sh)); o[5] = range_limit(DESCALE(t12 - t1, sh));
    o[3] = range_limit(DESCALE(t13 + t0, sh)); o[4] = range_limit(DESCALE(t13 - t0, sh));
#endif
  }
}

static __device__ __forceinline__ int colsum(const uint8_t* c, int hw, int i, int ifar, int j) {
  return 3 * (int)c[i * hw + j] + (int)c[ifar * hw + j];
}
static __device__ __forceinline__ int upsample(const uint8_t* c, int hw, int Y, int X) {
  int i = Y >> 1, ifar = (Y & 1) ? min(i + 1, hw - 1) : max(i - 1, 0), j = X >> 1;
  int cs = colsum(c, hw, i, ifar, j);
  if ((X & 1) == 0) return (3 * cs + colsum(c, hw, i, ifar, max(j - 1, 0)) + 8) >> 4;
  return (3 * cs + colsum(c, hw, i, ifar, min(j + 1, hw - 1)) + 7) >> 4;
}

// inter: [batch][3][S][SS_SIZE]
// One block = one source row y and SS_PREP_BLOCK consecutive output columns. The upsampled, colour-converted
// source pixels the block needs (about 128 * scale + taps) are computed once into shared memory
// instead of once per tap; identical arithmetic, so the result is unchanged.
static __device__ __forceinline__ void rgb_at(const uint8_t* Yp, const uint8_t* Up, const uint8_t* Vp, const int* tab,
                                              int y, int sx, int& r, int& g, int& bl) {
  constexpr int S = SS_COEF_EDGE, hw = S / 2;
  int yy = Yp[y * S + sx], cb = upsample(Up, hw, y, sx), cr = upsample(Vp, hw, y, sx);
#ifndef SS_TAB_LOOKUP
  // libjpeg-turbo's ycc_rgb tables (ss_coef_host.cpp) computed inline: same integers, no
  // divergent table loads. FIX(1.40200) = 91881, FIX(1.77200) = 116130, FIX(0.71414) = 46802,
  // FIX(0.34414) = 22554; >> is an arithmetic shift, as in the host table construction.
  (void)tab;
  int xcr = cr - 128, xcb = cb - 128;
  r = min(max(yy + ((91881 * xcr + 32768) >> 16), 0), 255);
  g = min(max(yy + (((-22554 * xcb + 32768) + (-46802 * xcr)) >> 16), 0), 255);
  bl = min(max(yy + ((116130 * xcb + 32768) >> 16), 0), 255);
#else
  r = min(max(yy + tab[cr], 0), 255);
  g = min(max(yy + ((tab[768 + cb] + tab[512 + cr]) >> 16), 0), 255);
  bl = min(max(yy + tab[256 + cb], 0), 255);
#endif
}
#define SS_HPASS_SMEM 512
#ifndef SS_PREP_BLOCK
#define SS_PREP_BLOCK 192  // 576 output columns = 3 x 192: no partially idle blocks (128 left half a block idle)
#endif
__global__ void __launch_bounds__(SS_PREP_BLOCK) ss_coef_hpass(const SSResizeInfo* info, const uint8_t* yuv, const int* hidx, const int* hk,
                              const int* tab, uint8_t* inter) {
  constexpr int S = SS_COEF_EDGE, OUT = SS_SIZE, taps = SS_COEF_TAPS, hw = S / 2;
  int b = blockIdx.z;
  if (info[b].already_chw != 2) return;  // uniform per block
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
  bool valid = x < OUT;
  const uint8_t* Yp = yuv + size_t(b) * SS_COEF_YUV;
  const uint8_t* Up = Yp + S * S;
  const uint8_t* Vp = Up + hw * hw;
  __shared__ int lo_s, hi_s;
  __shared__ uint8_t sr[SS_HPASS_SMEM], sg[SS_HPASS_SMEM], sb[SS_HPASS_SMEM];
  if (threadIdx.x == 0) { lo_s = S; hi_s = -1; }
  __syncthreads();
  if (valid) {
    int lo = S, hi = -1;
    for (int t = 0; t < taps; t++) { int sx = hidx[x * taps + t]; lo = min(lo, sx); hi = max(hi, sx); }
    atomicMin(&lo_s, lo); atomicMax(&hi_s, hi);
  }
  __syncthreads();
  int lo = lo_s, n = hi_s - lo_s + 1;
  bool cached = n <= SS_HPASS_SMEM;
  if (cached) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      int r, g, bl; rgb_at(Yp, Up, Vp, tab, y, lo + i, r, g, bl);
      sr[i] = (uint8_t)r; sg[i] = (uint8_t)g; sb[i] = (uint8_t)bl;
    }
  }
  __syncthreads();
  if (!valid) return;
  int ar = 1 << 21, ag = 1 << 21, ab = 1 << 21;
  for (int t = 0; t < taps; t++) {
    int sx = hidx[x * taps + t], k = hk[x * taps + t];
    int r, g, bl;
    if (cached) { r = sr[sx - lo]; g = sg[sx - lo]; bl = sb[sx - lo]; }
    else rgb_at(Yp, Up, Vp, tab, y, sx, r, g, bl);
    ar += r * k; ag += g * k; ab += bl * k;
  }
  size_t plane = size_t(S) * OUT, o = (size_t(b) * 3 * S + y) * OUT + x;
  inter[o] = (uint8_t)min(max(ar >> 22, 0), 255);
  inter[o + plane] = (uint8_t)min(max(ag >> 22, 0), 255);
  inter[o + 2 * plane] = (uint8_t)min(max(ab >> 22, 0), 255);
}

#ifndef SS_HPASS2
#define SS_HPASS2 1
#endif
#define SS_HP2_SPAN 512   // source columns of one column tile (192 outputs need about 350)
#ifndef SS_HP2_ROWS
#define SS_HP2_ROWS 4
#endif
__global__ void __launch_bounds__(SS_PREP_BLOCK) ss_coef_hpass2(const SSResizeInfo* info, const uint8_t* yuv, const int* hidx, const int* hk,
                                                                uint8_t* inter) {
  constexpr int S = SS_COEF_EDGE, OUT = SS_SIZE, taps = SS_COEF_TAPS, hw = S / 2, R = SS_HP2_ROWS;
  const int b = blockIdx.z;
  if (info[b].already_chw != 2) return;  // uniform per block
  const int x0 = blockIdx.x * blockDim.x, x = x0 + threadIdx.x, xl = min(OUT, x0 + (int)blockDim.x) - 1;
  const int y0 = R * blockIdx.y;
  const uint8_t* Yp = yuv + size_t(b) * SS_COEF_YUV;
  const uint8_t* Up = Yp + S * S;
  const uint8_t* Vp = Up + hw * hw;
  // source columns of this tile (taps are sorted; padded taps repeat the first index with weight 0)
  int lo = S, hi = -1;
  for (int t = 0; t < taps; t++) { lo = min(lo, hidx[x0 * taps + t]); hi = max(hi, hidx[xl * taps + t]); }
  const int n = hi - lo + 1;
  const int jlo = max(0, (lo >> 1) - 1), jhi = min(hw - 1, (hi >> 1) + 1), nc = jhi - jlo + 1;
  __shared__ short cs[R][2][SS_HP2_SPAN / 2 + 4];      // [row][Cb, Cr][column]: 3 * nearer chroma row + farther row
  __shared__ uchar4 srgb[R][SS_HP2_SPAN];
  for (int k = threadIdx.x; k < R * nc; k += blockDim.x) {
    const int r = k / nc, kk = k - r * nc, j = jlo + kk, Y = y0 + r, ci = Y >> 1;
    const int far = (Y & 1) ? min(ci + 1, hw - 1) : max(ci - 1, 0);
    cs[r][0][kk] = (short)(3 * Up[ci * hw + j] + Up[far * hw + j]);
    cs[r][1][kk] = (short)(3 * Vp[ci * hw + j] + Vp[far * hw + j]);
  }
  __syncthreads();
  const int lo4 = lo & ~3, n4 = (hi - lo4 + 4) >> 2;          // groups of four columns starting at lo4
  for (int k = threadIdx.x; k < R * n4; k += blockDim.x) {
    const int r = k / n4, g = k - r * n4, sx0 = lo4 + 4 * g;
    const uchar4 y4 = *reinterpret_cast<const uchar4*>(Yp + (y0 + r) * S + sx0);
    const short* cu = cs[r][0]; const short* cv = cs[r][1];
    const int yv[4] = {y4.x, y4.y, y4.z, y4.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int sx = sx0 + e, i = sx - lo;
      if (i < 0 || i >= n) continue;
      const int j = sx >> 1;
      int cb, cr;
      if ((sx & 1) == 0) {
        const int jm = max(j - 1, 0) - jlo;
        cb = (3 * cu[j - jlo] + cu[jm] + 8) >> 4; cr = (3 * cv[j - jlo] + cv[jm] + 8) >> 4;
      } else {
        const int jp = min(j + 1, hw - 1) - jlo;
        cb = (3 * cu[j - jlo] + cu[jp] + 7) >> 4; cr = (3 * cv[j - jlo] + cv[jp] + 7) >> 4;
      }
      const int xcr = cr - 128, xcb = cb - 128, yy = yv[e];
      uchar4 px;
      px.x = (uint8_t)min(max(yy + ((91881 * xcr + 32768) >> 16), 0), 255);
      px.y = (uint8_t)min(max(yy + (((-22554 * xcb + 32768) + (-46802 * xcr)) >> 16), 0), 255);
      px.z = (uint8_t)min(max(yy + ((116130 * xcb + 32768) >> 16), 0), 255);
      px.w = 0;
      srgb[r][i] = px;
    }
  }
  __syncthreads();
  if (x >= OUT) return;
  int a[R][3];
#pragma unroll
  for (int r = 0; r < R; ++r) a[r][0] = a[r][1] = a[r][2] = 1 << 21;
  for (int t = 0; t < taps; t++) {
    const int i = hidx[x * taps + t] - lo, k = hk[x * taps + t];
#pragma unroll
    for (int r = 0; r < R; ++r) { const uchar4 px = srgb[r][i]; a[r][0] += px.x * k; a[r][1] += px.y * k; a[r][2] += px.z * k; }
  }
  const size_t plane = size_t(S) * OUT;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const size_t o = (size_t(b) * 3 * S + y0 + r) * OUT + x;
    inter[o] = (uint8_t)min(max(a[r][0] >> 22, 0), 255);
    inter[o + plane] = (uint8_t)min(max(a[r][1] >> 22, 0), 255);
    inter[o + 2 * plane] = (uint8_t)min(max(a[r][2] >> 22, 0), 255);
  }
}

__global__ void ss_coef_vpass(const SSResizeInfo* info, const uint8_t* inter, const int* vidx, const int* vk,
                              uint8_t* out) {
  constexpr int S = SS_COEF_EDGE, OUT = SS_SIZE, taps = SS_COEF_TAPS;
  int x = blockIdx.x * blockDim.x + threadIdx.x, yo = blockIdx.y, b = blockIdx.z;
  if (x >= OUT || info[b].already_chw != 2) return;
  size_t plane = size_t(S) * OUT;
  const uint8_t* base = inter + size_t(b) * 3 * plane;
  int a0 = 1 << 21, a1 = 1 << 21, a2 = 1 << 21;
  for (int t = 0; t < taps; t++) {
    int sy = vidx[yo * taps + t], k = vk[yo * taps + t];
    size_t o = size_t(sy) * OUT + x;
    a0 += base[o] * k; a1 += base[o + plane] * k; a2 += base[o + 2 * plane] * k;
  }
  constexpr size_t area = size_t(OUT) * OUT;
  uint8_t* dst = out + size_t(b) * 3 * area + size_t(yo) * OUT + x;
  dst[0] = (uint8_t)min(max(a0 >> 22, 0), 255);
  dst[area] = (uint8_t)min(max(a1 >> 22, 0), 255);
  dst[2 * area] = (uint8_t)min(max(a2 >> 22, 0), 255);
}

#ifndef SS_VPASS_VEC
#define SS_VPASS_VEC 1
#endif
__global__ void ss_coef_vpass4(const SSResizeInfo* info, const uint8_t* inter, const int* vidx, const int* vk, uint8_t* out) {
  constexpr int S = SS_COEF_EDGE, OUT = SS_SIZE, taps = SS_COEF_TAPS;
  const int x4 = blockIdx.x * blockDim.x + threadIdx.x, yo = blockIdx.y, b = blockIdx.z;
  if (x4 * 4 >= OUT || info[b].already_chw != 2) return;
  const size_t plane = size_t(S) * OUT;
  const uint8_t* base = inter + size_t(b) * 3 * plane + x4 * 4;
  int a[3][4];
#pragma unroll
  for (int c = 0; c < 3; ++c)
#pragma unroll
    for (int e = 0; e < 4; ++e) a[c][e] = 1 << 21;
#pragma unroll
  for (int t = 0; t < taps; t++) {
    const int sy = vidx[yo * taps + t], k = vk[yo * taps + t];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const uchar4 v = *reinterpret_cast<const uchar4*>(base + c * plane + size_t(sy) * OUT);
      a[c][0] += v.x * k; a[c][1] += v.y * k; a[c][2] += v.z * k; a[c][3] += v.w * k;
    }
  }
  constexpr size_t area = size_t(OUT) * OUT;
  uint8_t* dst = out + size_t(b) * 3 * area + size_t(yo) * OUT + x4 * 4;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    uchar4 r;
    r.x = (uint8_t)min(max(a[c][0] >> 22, 0), 255); r.y = (uint8_t)min(max(a[c][1] >> 22, 0), 255);
    r.z = (uint8_t)min(max(a[c][2] >> 22, 0), 255); r.w = (uint8_t)min(max(a[c][3] >> 22, 0), 255);
    *reinterpret_cast<uchar4*>(dst + c * area) = r;
  }
}

extern "C" cudaError_t ss_launch_coef(const uint8_t* const* inputs, uint8_t* output, const SSResizeInfo* info,
                                      const SSCoefTables* t, cudaStream_t stream) {
  constexpr int S = SS_COEF_EDGE, per = (S / 8) * (S / 8) + 2 * (S / 16) * (S / 16);
  constexpr long long total = (long long)per * SS_BATCH;
  ss_coef_idct<<<(unsigned)((total + SS_IDCT_T - 1) / SS_IDCT_T), SS_IDCT_T, 0, stream>>>(inputs, info, t->yuv);
  dim3 block(SS_PREP_BLOCK), gh((SS_SIZE + SS_PREP_BLOCK - 1) / SS_PREP_BLOCK, S, SS_BATCH),
      gv((SS_SIZE + SS_PREP_BLOCK - 1) / SS_PREP_BLOCK, SS_SIZE, SS_BATCH);
#if SS_HPASS2
  ss_coef_hpass2<<<dim3((SS_SIZE + SS_PREP_BLOCK - 1) / SS_PREP_BLOCK, S / SS_HP2_ROWS, SS_BATCH), block, 0, stream>>>(info, t->yuv, t->idx, t->kk, t->inter);
#else
  ss_coef_hpass<<<gh, block, 0, stream>>>(info, t->yuv, t->idx, t->kk, t->tab, t->inter);
#endif
#if SS_VPASS_VEC
  static_assert(SS_SIZE % 4 == 0, "vertical pass works on groups of four columns");
  ss_coef_vpass4<<<dim3((SS_SIZE / 4 + 143) / 144, SS_SIZE, SS_BATCH), 144, 0, stream>>>(info, t->inter, t->idx, t->kk, output);
#else
  ss_coef_vpass<<<gv, block, 0, stream>>>(info, t->inter, t->idx, t->kk, output);
#endif
  return cudaGetLastError();
}

// GPU warm-up (init only, synthetic): spin every SM for `cycles` clock cycles so the GPU leaves its
// idle clock state before the timed window starts.
__global__ void ss_gpu_spin(long long cycles, int* sink) {
  long long start = clock64();
  int acc = threadIdx.x;
  while (clock64() - start < cycles) acc = acc * 1664525 + 1013904223;
  if (acc == 0x7fffffff) *sink = acc;
}
extern "C" void ss_gpu_warm(double seconds) {
  int* sink = nullptr;
  cudaMalloc((void**)&sink, sizeof(int));
  int clock_khz = 0, sms = 0;
  cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  long long cycles = (long long)(seconds * clock_khz * 1000.0);
  ss_gpu_spin<<<sms * 4, 256>>>(cycles, sink);
}
