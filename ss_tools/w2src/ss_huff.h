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
};
void ss_huff_alloc(SSHuffWork* w, int max_segments);
// Asynchronously decode n prepared images (descriptors imgs[i] on the device, entropy data at
// raw + i * raw_stride) into coefficient payloads at out + i * out_stride (int16 elements).
// Descriptors must have seg0 set (cumulative nseg); nseg = width = height = 0 skips an image.
// Runs `passes` synchronisation passes; afterwards *w->flag_host (valid once the stream reaches this
// point) is nonzero if the last pass still changed something, i.e. more passes are needed.
void ss_huff_launch(const SSHuffImage* imgs, const unsigned char* raw, size_t raw_stride, int n, int total_segments, short* out,
                    size_t out_stride, SSHuffWork* w, int passes, cudaStream_t stream);
