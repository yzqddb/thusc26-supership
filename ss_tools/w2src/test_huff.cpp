// Compare GPU Huffman decoding (slot layout) with libjpeg's coefficients and time it.
#include "ss_huff.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <vector>

extern "C" int ss_decode_coef(const unsigned char*, unsigned long, short*, size_t, int*, int*);

static std::vector<unsigned char> slurp(const std::string& p) {
  FILE* f = std::fopen(p.c_str(), "rb"); std::vector<unsigned char> v;
  if (!f) return v; std::fseek(f, 0, SEEK_END); v.resize(std::ftell(f)); std::fseek(f, 0, SEEK_SET);
  if (std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear(); std::fclose(f); return v;
}

int main(int argc, char** argv) {
  std::string dir = argv[1];
  int passes = argc > 2 ? std::atoi(argv[2]) : 40;
  int batch = argc > 3 ? std::atoi(argv[3]) : 200;
  std::vector<std::string> files;
  if (DIR* d = opendir(dir.c_str())) { while (auto* e = readdir(d)) if (std::strstr(e->d_name, ".jpg")) files.push_back(dir + "/" + e->d_name); closedir(d); }
  std::sort(files.begin(), files.end());
  int n = (int)files.size();
  const size_t slot = 1 << 20, stride = 256 + 1024 * 1024 * 3 / 2;
  unsigned char* host; cudaHostAlloc((void**)&host, size_t(n) * slot, 0);
  SSHuffImage* hinfo; cudaHostAlloc((void**)&hinfo, size_t(n) * sizeof(SSHuffImage), 0);
  SSHuffImage* dinfo; cudaMalloc((void**)&dinfo, size_t(n) * sizeof(SSHuffImage));
  std::vector<std::vector<unsigned char>> blobs(n);
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < n; ++i) {
    blobs[i] = slurp(files[i]);
    int rc = ss_huff_prepare(blobs[i].data(), blobs[i].size(), &hinfo[i], host + size_t(i) * slot, slot);
    if (rc != 0) { std::printf("prepare failed %d for %s\n", rc, files[i].c_str()); return 1; }
  }
  double prep = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  unsigned char* raw; short* out;
  cudaMalloc((void**)&raw, size_t(n) * slot); cudaMalloc((void**)&out, size_t(n) * stride * 2);
  SSHuffWork w; ss_huff_alloc(&w, int((slot * 8 / SS_HUFF_SEG_BITS + 1) * batch));
  cudaStream_t st; cudaStreamCreate(&st);
  double best = 1e9; int bad_flag = 0;
  for (int r = 0; r < 4; ++r) {
    auto a = std::chrono::steady_clock::now();
    for (int b0 = 0; b0 < n; b0 += batch) {
      int m = std::min(batch, n - b0), total = 0;
      for (int i = 0; i < m; ++i) {
        hinfo[b0 + i].seg0 = total; total += hinfo[b0 + i].nseg;
      }
      for (int i = 0; i < m; ++i) cudaMemcpyAsync(raw + size_t(b0 + i) * slot, host + size_t(b0 + i) * slot, ss_huff_entropy_bytes(&hinfo[b0 + i]), cudaMemcpyHostToDevice, st);
      cudaMemcpyAsync(dinfo + b0, hinfo + b0, m * sizeof(SSHuffImage), cudaMemcpyHostToDevice, st);
      static const int nph = std::getenv("NPH") ? std::atoi(std::getenv("NPH")) : 0;
      ss_huff_launch_mp(dinfo + b0, raw + size_t(b0) * slot, slot, m, total, out + size_t(b0) * stride, stride, &w, passes, nph, st);
      cudaError_t e = cudaStreamSynchronize(st);
      if (e != cudaSuccess) { std::printf("CUDA error %s at batch %d\n", cudaGetErrorString(e), b0); return 2; }
      bad_flag |= *w.flag_host;
    }
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
  }
  std::vector<short> gpu(size_t(n) * stride), ref(stride);
  cudaMemcpy(gpu.data(), out, gpu.size() * 2, cudaMemcpyDeviceToHost);
  long long bad = 0, bad_imgs = 0;
  for (int i = 0; i < n; ++i) {
    int ww, hh; std::fill(ref.begin(), ref.end(), 0);
    if (ss_decode_coef(blobs[i].data(), blobs[i].size(), ref.data(), stride * 2, &ww, &hh) != 0) return 1;
    long long b = 0; size_t first = 0;
    for (size_t k = 0; k < stride; ++k) if (gpu[i * stride + k] != ref[k]) { if (!b) first = k; ++b; }
    if (b && bad_imgs < 3) std::printf("image %d: %lld bad, first at %zu (gpu %d ref %d)\n", i, b, first, gpu[i * stride + first], ref[first]);
    bad += b; bad_imgs += b != 0;
  }
  std::printf("%d images, batch %d, %d passes: CPU prepare %.2f ms total, GPU (copy+decode) %.3f ms, not converged: %d\n",
              n, batch, passes, prep * 1e3, best * 1e3, bad_flag);
  std::printf("mismatching int16 values: %lld (%lld images)\n", bad, bad_imgs);
  return bad != 0;
}
