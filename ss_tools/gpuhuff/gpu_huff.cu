#include "gpu_huff.h"
#include <cub/block/block_scan.cuh>

#ifndef SS_HUFF_THREADS
#define SS_HUFF_THREADS 1024
#endif

__device__ __constant__ uint8_t natural[64] = {
 0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,
 35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63};

__device__ __forceinline__ uint32_t peek(const uint8_t* d, int pos) {
    int b = pos >> 3, shift = pos & 7;
    uint32_t x = (uint32_t(d[b]) << 24) | (uint32_t(d[b+1]) << 16) |
                 (uint32_t(d[b+2]) << 8) | d[b+3];
    return shift ? (x << shift) | (uint32_t(d[b+4]) >> (8-shift)) : x;
}
__device__ __forceinline__ int symbol(const HuffTable& t, uint32_t bits, int& len) {
    int hit = t.lookup[bits >> 24];
    if (hit) { len = hit >> 8; return hit & 255; }
    for (int k = 9; k <= 16; ++k) {
        int code = bits >> (32-k), idx = code+t.offset[k];
        if (code <= t.maxcode[k] && idx >= 0 && idx < t.count) {
            len = k; return t.values[idx];
        }
    }
    len = 1; return -1;
}
__device__ __forceinline__ int coefficient_index(const HuffImage& im, int block) {
    int mcu = block / 6, sub = block % 6, mw = im.width / 16;
    int x = mcu % mw, y = mcu / mw;
    if (sub < 4) return ((y*2 + sub/2)*(mw*2) + x*2 + sub%2)*64 + 256;
    return 256 + im.width*im.height + (sub-4)*(im.width*im.height/4) + (y*mw+x)*64;
}

// State: absolute bit offset, block mod 6, next zigzag coefficient, unused.
// Guessed states may be invalid; move forward on an invalid symbol. Once the
// preceding segment is correct, deterministic decoding supplies the true state.
template<bool Write>
__device__ int4 walk(const uint8_t* data, const HuffImage& im, int4 s, int end,
                    int& complete, int first_block, int16_t* out, int* status = nullptr) {
    complete = 0;
    const int blocks = im.width*im.height/256*6;
    while (s.x < end) {
        if constexpr (Write) if (first_block+complete >= blocks) break;
        int comp = s.y < 4 ? 0 : s.y-3;
        uint32_t bits = peek(data, s.x);
        int len, value, nextk;
        int sym = symbol(im.table[s.z == 0 ? im.dc[comp] : im.ac[comp]], bits, len);
        int destk = s.z;
        if (sym < 0) {
            if constexpr (Write) atomicExch(status, -2);
            ++s.x; s.z = 0; continue;
        }
        if (s.z == 0) {
            int n = sym;
            if (n > 11) {
                if constexpr (Write) atomicExch(status, -2);
                ++s.x; continue;
            }
            value = n ? int((bits << len) >> (32-n)) : 0;
            if (n && value < (1 << (n-1))) value += 1 - (1 << n);
            len += n; nextk = 1;
        } else {
            int n = sym & 15, run = sym >> 4;
            if (!n) {
                value = 0;
                nextk = run == 15 ? s.z + 16 : 64;
                if (run != 0 && run != 15) {
                    if constexpr (Write) atomicExch(status, -2);
                    ++s.x; s.z = 0; continue;
                }
                destk = -1;
            } else {
                destk += run; nextk = destk + 1;
                value = int((bits << len) >> (32-n));
                if (value < (1 << (n-1))) value += 1 - (1 << n);
                len += n;
            }
            if (nextk > 64 || n > 10) {
                if constexpr (Write) atomicExch(status, -2);
                ++s.x; s.z = 0; continue;
            }
        }
        if constexpr (Write) {
            if (s.x+len > im.bytes*8) atomicExch(status, -2);
            int block = first_block + complete;
            if (destk >= 0 && block < blocks && s.x + len <= im.bytes*8)
                out[coefficient_index(im, block) + natural[destk]] = value;
        }
        s.x += len; s.z = nextk;
        if (s.z == 64) { s.z = 0; s.y = (s.y+1)%6; ++complete; }
    }
    return s;
}

__global__ void decode_segments(const uint8_t* entropy, const HuffImage* images,
                               int segbits, int16_t* output, size_t stride, HuffScratch scratch) {
    const HuffImage& im = images[blockIdx.x];
    if (!im.bytes) {
        if (threadIdx.x == 0) scratch.passes[blockIdx.x] = 0;
        return; // mixed batches: caller copies CPU fallback data after this kernel
    }
    const uint8_t* data = entropy + im.offset;
    int16_t* out = output + blockIdx.x*stride;
    int4* a = scratch.a + im.segment0;
    int4* b = scratch.b + im.segment0;
    int* counts = scratch.counts + im.segment0;
    int* starts = scratch.starts + im.segment0;
    __shared__ int changed, done;
    for (int j = threadIdx.x; j < im.segments; j += blockDim.x)
        a[j] = make_int4(min((j+1)*segbits, im.bytes*8), 0, 0, 0);
    if (threadIdx.x == 0) { done = 0; scratch.passes[blockIdx.x] = -1; }
    __syncthreads();
    // The correct prefix advances by at least one segment per round, even if
    // a particular JPEG does not self-synchronise quickly. No heuristic cutoff.
    for (int pass = 0; pass <= im.segments; ++pass) {
        if (threadIdx.x == 0) changed = 0;
        __syncthreads();
        for (int j = threadIdx.x; j < im.segments; j += blockDim.x) {
            int4 s = j ? a[j-1] : make_int4(0,0,0,0);
            int count;
            int4 v = walk<false>(data, im, s, min((j+1)*segbits, im.bytes*8), count, 0, nullptr);
            b[j] = v; counts[j] = count;
            if (v.x != a[j].x || v.y != a[j].y || v.z != a[j].z) atomicExch(&changed, 1);
        }
        __syncthreads();
        int4* t = a; a = b; b = t;
        bool converged = !changed;
        // Every warp must read the decision before thread 0 resets changed
        // for the next pass. Otherwise different warps can exit different rounds.
        __syncthreads();
        if (converged) {
            if (threadIdx.x == 0) { done = 1; scratch.passes[blockIdx.x] = pass+1; }
            break;
        }
    }
    __syncthreads();
    if (!done) return;
    if (threadIdx.x == 0) {
        int sum = 0;
        for (int j = 0; j < im.segments; ++j) { starts[j] = sum; sum += counts[j]; }
        if (sum != im.width*im.height/256*6) { scratch.passes[blockIdx.x] = -2; done = 0; }
        out[0] = 0x5343; out[1] = im.width; out[2] = im.height;
    }
    for (int k = threadIdx.x; k < 192; k += blockDim.x) out[64+k] = im.quant[k];
    __syncthreads();
    if (!done) return;
    for (int j = threadIdx.x; j < im.segments; j += blockDim.x) {
        int count;
        walk<true>(data, im, j ? a[j-1] : make_int4(0,0,0,0), min((j+1)*segbits, im.bytes*8),
                   count, starts[j], out, scratch.passes+blockIdx.x);
    }
}

__global__ void integrate_dc(const HuffImage* images, int16_t* output, size_t stride) {
    using Scan = cub::BlockScan<int,256>;
    __shared__ Scan::TempStorage tmp;
    __shared__ int carry;
    const HuffImage& im = images[blockIdx.x];
    if (!im.bytes) return;
    int16_t* out = output + blockIdx.x*stride;
    int comp = blockIdx.y;
    int n = im.width*im.height/256*(comp == 0 ? 4 : 1);
    if (threadIdx.x == 0) carry = 0;
    __syncthreads();
    for (int base = 0; base < n; base += blockDim.x) {
        int i = base + threadIdx.x;
        int block = comp == 0 ? (i/4)*6 + i%4 : i*6+comp+3;
        int idx = i < n ? coefficient_index(im,block) : 0;
        int x = i < n ? out[idx] : 0, sum;
        Scan(tmp).InclusiveSum(x, sum);
        sum += carry;
        __syncthreads();
        if (i < n) out[idx] = sum;
        if (threadIdx.x == 255) carry = sum;
        __syncthreads();
    }
}

cudaError_t huff_alloc(HuffScratch* w, int images, int segments) {
    *w = {};
    if (images <= 0 || segments <= 0) return cudaErrorInvalidValue;
    cudaError_t e;
    if ((e=cudaMalloc(&w->a, size_t(segments)*sizeof(int4))) != cudaSuccess ||
        (e=cudaMalloc(&w->b, size_t(segments)*sizeof(int4))) != cudaSuccess ||
        (e=cudaMalloc(&w->counts, size_t(segments)*sizeof(int))) != cudaSuccess ||
        (e=cudaMalloc(&w->starts, size_t(segments)*sizeof(int))) != cudaSuccess ||
        (e=cudaMalloc(&w->passes, size_t(images)*sizeof(int))) != cudaSuccess) {
        huff_free(w); return e;
    }
    return cudaSuccess;
}
void huff_free(HuffScratch* w) {
    cudaFree(w->a); cudaFree(w->b); cudaFree(w->counts); cudaFree(w->starts); cudaFree(w->passes);
    *w = {};
}
cudaError_t huff_decode(const uint8_t* entropy, const HuffImage* images, int n, int segbits,
                       int16_t* out, size_t stride, HuffScratch* w, cudaStream_t stream) {
    if (n <= 0 || segbits < 32) return cudaErrorInvalidValue;
    cudaError_t e = cudaMemsetAsync(out, 0, size_t(n)*stride*sizeof(int16_t), stream);
    if (e != cudaSuccess) return e;
    decode_segments<<<n,SS_HUFF_THREADS,0,stream>>>(entropy,images,segbits,out,stride,*w);
    e = cudaGetLastError(); if (e != cudaSuccess) return e;
    integrate_dc<<<dim3(n,3),256,0,stream>>>(images,out,stride);
    return cudaGetLastError();
}
