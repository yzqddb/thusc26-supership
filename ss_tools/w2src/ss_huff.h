#pragma once
// GPU Huffman decoding of baseline JPEGs (3 components, 4:2:0, no restart markers) into the
// coefficient payload consumed by ss_coef.cu: int16 [256 header: magic, w, h, 0, ..., quant tables
// (natural order) at 64/128/192] [Y blocks raster][Cb blocks][Cr blocks], quantized, natural order.
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

#ifndef SS_HUFF_SEG_BITS
#define SS_HUFF_SEG_BITS 1024
#endif

struct SSHuffTable {
  int maxcode[18];   // index = code length 1..16, -1 when no code of that length
  int valoff[18];    // valptr - mincode
  uint8_t val[256];
  uint16_t lut[512];  // 9-bit lookahead: (length << 8) | symbol, 0 = slow path
};

struct SSHuffImage {
  long long byte_off;  // offset of the unstuffed entropy data in the shared entropy buffer
  long long nbits;     // entropy data length in bits
  int seg0, nseg;      // first global segment index, number of segments
  int width, height;   // multiples of 16
  int dc[3], ac[3];    // table slot (0..3) of each component
  SSHuffTable tab[4];
  short quant[192];    // natural order, Y/Cb/Cr
  // Combined lookup per component (Y, Cb, Cr) and symbol kind (AC, DC): 9 lookahead bits ->
  // code + value bits | z advance << 5 | value bit count << 12 (DC: advance 1; AC value: run + 1; ZRL: 16;
  // EOB: 64). 0 = code longer than 9 bits (resolved through tab[]).
  unsigned short comb[6][512];
};


// CPU: parse markers, fill *info and write the unstuffed, 4-byte padded entropy data to entropy.
// Returns 0 on success, 1 if not eligible (progressive, restarts, sampling...), -1 if malformed.
int ss_huff_prepare(const unsigned char* jpeg, size_t size, SSHuffImage* info, unsigned char* entropy, size_t capacity);
size_t ss_huff_entropy_bytes(const SSHuffImage* info);  // bytes to copy to the device

struct SSHuffWork {
  int max_segments;
  int4* rec_a; int4* rec_b;
  unsigned char* dirty_a; unsigned char* dirty_b;
  int* counts; int* starts;
  int* flag; int* flag_host;
  // SS_HUFF_DCFOLD: per-segment DC difference sums (Y, Cb, Cr) and the DC predictors at each segment start
  int4* dcsum = nullptr; int4* dcstart = nullptr;
  // multi-phase early stop (SS_HUFF_ES builds, ss_huff_launch_mp): per-phase checkpoints and their counts,
  // merged checkpoints per segment, and each phase path's end state and block count
  unsigned* es_l1 = nullptr; unsigned char* es_n1 = nullptr;
  unsigned* es_ck = nullptr; unsigned char* es_n = nullptr; int4* es_end = nullptr; int* es_cnt = nullptr;
};
void ss_huff_alloc(SSHuffWork* w, int max_segments);
// CPU: decode the symbols of one prepared image sequentially (no coefficients are stored) and record the
// state at the start of every segment (rec: 4 ints per segment, as the device int4 records) and the number
// of blocks started before it (starts). This is the fixed point the GPU synchronisation passes converge to.
void ss_huff_cpu_sync(const SSHuffImage* info, const unsigned char* entropy, int* rec, int* starts);
// The same for up to SS_HUFF_SYNC_WAYS images at once: the symbol chains of different images are independent,
// so one core advances them in an interleaved loop (the per-symbol work is a chain of dependent loads).
#define SS_HUFF_SYNC_WAYS 8   // images per call (claimed together by a prepare thread); 4 are walked interleaved at a time
void ss_huff_cpu_sync_multi(int count, const SSHuffImage* const* info, const unsigned char* const* entropy, int* const* rec, int* const* starts);
// The previous walker (4 interleaved chains, the remainder one by one), kept for checks.
void ss_huff_cpu_sync_multi_old(int count, const SSHuffImage* const* info, const unsigned char* const* entropy, int* const* rec, int* const* starts);
// Like ss_huff_launch, but the segment states come from ss_huff_cpu_sync: rec / starts hold the records of
// all images of the group consecutively (image i at segment seg0), in pinned host memory that stays
// valid until the stream reaches this point. No synchronisation passes run; *w->flag_host becomes 0.
void ss_huff_launch_presync(const SSHuffImage* imgs, const unsigned char* raw, size_t raw_stride, int n, int total_segments,
                            short* out, size_t out_stride, SSHuffWork* w, const int* rec, const int* starts, cudaStream_t stream);
// Asynchronously decode n prepared images (descriptors imgs[i] on the device, entropy data at
// raw + i * raw_stride) into coefficient payloads at out + i * out_stride (int16 elements).
// Descriptors must have seg0 set (cumulative nseg); nseg = width = height = 0 skips an image.
// Runs `passes` synchronisation passes; afterwards *w->flag_host (valid once the stream reaches this
// point) is nonzero if the last pass still changed something, i.e. more passes are needed.
void ss_huff_launch(const SSHuffImage* imgs, const unsigned char* raw, size_t raw_stride, int n, int total_segments, short* out,
                    size_t out_stride, SSHuffWork* w, int passes, cudaStream_t stream);
// Same result; pass 1 decodes each segment from nph block-in-MCU phases and later passes stop as soon as they meet
// one of those paths (shorter synchronisation latency for a chunk that the pipeline waits on). Needs an
// SS_HUFF_ES build; otherwise (or nph < 1) it is ss_huff_launch.
void ss_huff_launch_mp(const SSHuffImage* imgs, const unsigned char* raw, size_t raw_stride, int n, int total_segments, short* out,
                       size_t out_stride, SSHuffWork* w, int passes, int nph, cudaStream_t stream);
