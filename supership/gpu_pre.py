"""GPU preprocessing kernels (NVRTC + CUDA driver API through ctypes, no nvcc needed).

yuv420 (tj3DecompressToYUV8, align 1) of an S x S JPEG  ->  uint8 NHWC 640 x 640 RGB, bit-exact
with: libjpeg-turbo RGB decode (h2v2 fancy upsampling + ycc_rgb_convert) followed by PIL's
BILINEAR resize (horizontal pass, uint8 rounding, vertical pass, uint8 rounding) - i.e. the
baseline's Image.convert("RGB") + torchvision v2 Resize([640, 640]).
"""

import ctypes
import glob
import os

import numpy as np

SRC = r'''
typedef unsigned char u8;
extern "C" {

__device__ __forceinline__ int colsum(const u8* c, int hw, int i, int ifar, int j) {
    return 3 * (int)c[i * hw + j] + (int)c[ifar * hw + j];
}

__device__ __forceinline__ int upsample(const u8* c, int hw, int Y, int X) {
    int i = Y >> 1;
    int ifar = (Y & 1) ? min(i + 1, hw - 1) : max(i - 1, 0);
    int j = X >> 1;
    int cs = colsum(c, hw, i, ifar, j);
    if ((X & 1) == 0) {
        int l = colsum(c, hw, i, ifar, max(j - 1, 0));
        return (3 * cs + l + 8) >> 4;
    }
    int r = colsum(c, hw, i, ifar, min(j + 1, hw - 1));
    return (3 * cs + r + 7) >> 4;
}

// Pass 1: YUV -> RGB at source row y, PIL horizontal resample to OUT columns.
// inter: [B][3][S][OUT] uint8
__global__ void yuv_hpass(const u8* __restrict__ yuv, long long stride, int S, int OUT, int taps,
                          const int* __restrict__ hidx, const int* __restrict__ hk,
                          const int* __restrict__ tab, u8* __restrict__ inter) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    int b = blockIdx.z;
    if (x >= OUT) return;
    const u8* Yp = yuv + b * stride;
    int hw = S / 2;
    const u8* Up = Yp + S * S;
    const u8* Vp = Up + hw * hw;
    const int* cr_r = tab;
    const int* cb_b = tab + 256;
    const int* cr_g = tab + 512;
    const int* cb_g = tab + 768;
    int ar = 1 << 21, ag = 1 << 21, ab = 1 << 21;
    for (int t = 0; t < taps; t++) {
        int sx = hidx[x * taps + t];
        int k = hk[x * taps + t];
        int yy = Yp[y * S + sx];
        int cb = upsample(Up, hw, y, sx);
        int cr = upsample(Vp, hw, y, sx);
        int r = yy + cr_r[cr];
        int g = yy + ((cb_g[cb] + cr_g[cr]) >> 16);
        int bl = yy + cb_b[cb];
        r = min(max(r, 0), 255); g = min(max(g, 0), 255); bl = min(max(bl, 0), 255);
        ar += r * k; ag += g * k; ab += bl * k;
    }
    long long o = (((long long)b * 3) * S + y) * OUT + x;
    long long plane = (long long)S * OUT;
    inter[o] = (u8)min(max(ar >> 22, 0), 255);
    inter[o + plane] = (u8)min(max(ag >> 22, 0), 255);
    inter[o + 2 * plane] = (u8)min(max(ab >> 22, 0), 255);
}

// Pass 1 for packed RGB input (HWC, S x S).
__global__ void rgb_hpass(const u8* __restrict__ rgb, long long stride, int S, int OUT, int taps,
                          const int* __restrict__ hidx, const int* __restrict__ hk,
                          u8* __restrict__ inter) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    int b = blockIdx.z;
    if (x >= OUT) return;
    const u8* p = rgb + b * stride + (long long)y * S * 3;
    int a0 = 1 << 21, a1 = 1 << 21, a2 = 1 << 21;
    for (int t = 0; t < taps; t++) {
        int sx = hidx[x * taps + t];
        int k = hk[x * taps + t];
        a0 += p[sx * 3] * k; a1 += p[sx * 3 + 1] * k; a2 += p[sx * 3 + 2] * k;
    }
    long long o = (((long long)b * 3) * S + y) * OUT + x;
    long long plane = (long long)S * OUT;
    inter[o] = (u8)min(max(a0 >> 22, 0), 255);
    inter[o + plane] = (u8)min(max(a1 >> 22, 0), 255);
    inter[o + 2 * plane] = (u8)min(max(a2 >> 22, 0), 255);
}

// Pass 2: vertical resample, write NHWC uint8 [B][OUT][OUT][3].
__global__ void vpass(const u8* __restrict__ inter, int S, int OUT, int taps,
                      const int* __restrict__ vidx, const int* __restrict__ vk,
                      u8* __restrict__ out, long long out_stride) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int yo = blockIdx.y;
    int b = blockIdx.z;
    if (x >= OUT) return;
    long long plane = (long long)S * OUT;
    const u8* base = inter + (long long)b * 3 * plane;
    int a0 = 1 << 21, a1 = 1 << 21, a2 = 1 << 21;
    for (int t = 0; t < taps; t++) {
        int sy = vidx[yo * taps + t];
        int k = vk[yo * taps + t];
        long long o = (long long)sy * OUT + x;
        a0 += base[o] * k; a1 += base[o + plane] * k; a2 += base[o + 2 * plane] * k;
    }
    u8* q = out + b * out_stride + ((long long)yo * OUT + x) * 3;
    q[0] = (u8)min(max(a0 >> 22, 0), 255);
    q[1] = (u8)min(max(a1 >> 22, 0), 255);
    q[2] = (u8)min(max(a2 >> 22, 0), 255);
}
}
'''


def _find(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    return None


class _Cuda:
    def __init__(self):
        import torch

        site = os.path.dirname(os.path.dirname(torch.__file__))
        nvrtc = _find([os.path.join(site, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*")]) or "libnvrtc.so"
        self.nvrtc = ctypes.CDLL(nvrtc)
        self.cu = ctypes.CDLL("libcuda.so.1")

    def compile(self, src, arch):
        n = self.nvrtc
        prog = ctypes.c_void_p()
        rc = n.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"gpu_pre.cu", 0, None, None)
        if rc:
            raise RuntimeError("nvrtcCreateProgram %d" % rc)
        opts = [("--gpu-architecture=sm_%d" % arch).encode(), b"--std=c++14"]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        rc = n.nvrtcCompileProgram(prog, len(opts), arr)
        if rc:
            size = ctypes.c_size_t()
            n.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
            buf = ctypes.create_string_buffer(size.value)
            n.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError("nvrtc compile failed: %s" % buf.value.decode(errors="replace"))
        size = ctypes.c_size_t()
        n.nvrtcGetCUBINSize(prog, ctypes.byref(size))
        cubin = ctypes.create_string_buffer(size.value)
        n.nvrtcGetCUBIN(prog, cubin)
        n.nvrtcDestroyProgram(ctypes.byref(prog))
        return cubin.raw

    def make_current(self, device_index):
        """Bind the device's primary context (the one the CUDA runtime/torch uses) to this thread."""
        dev = ctypes.c_int()
        self.cu.cuInit(0)
        self.cu.cuDeviceGet(ctypes.byref(dev), device_index)
        ctx = ctypes.c_void_p()
        rc = self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev)
        if rc:
            raise RuntimeError("cuDevicePrimaryCtxRetain %d" % rc)
        self.cu.cuCtxSetCurrent(ctx)

    def load(self, image, names):
        mod = ctypes.c_void_p()
        rc = self.cu.cuModuleLoadData(ctypes.byref(mod), image)
        if rc:
            raise RuntimeError("cuModuleLoadData %d" % rc)
        funcs = {}
        for name in names:
            f = ctypes.c_void_p()
            rc = self.cu.cuModuleGetFunction(ctypes.byref(f), mod, name.encode())
            if rc:
                raise RuntimeError("cuModuleGetFunction %s %d" % (name, rc))
            funcs[name] = f
        self.module = mod
        return funcs

    def launch(self, func, grid, block, args, stream):
        holders = []
        ptrs = (ctypes.c_void_p * len(args))()
        for i, (kind, value) in enumerate(args):
            h = kind(value)
            holders.append(h)
            ptrs[i] = ctypes.cast(ctypes.pointer(h), ctypes.c_void_p)
        rc = self.cu.cuLaunchKernel(func, grid[0], grid[1], grid[2], block[0], block[1], block[2],
                                    0, ctypes.c_void_p(stream), ptrs, None)
        if rc:
            raise RuntimeError("cuLaunchKernel %d" % rc)


def _ycc_tables():
    def fix(x):
        return int(x * (1 << 16) + 0.5)

    x = np.arange(256) - 128
    half = 1 << 15
    cr_r = [(fix(1.40200) * v + half) >> 16 for v in x]
    cb_b = [(fix(1.77200) * v + half) >> 16 for v in x]
    cr_g = [-fix(0.71414) * v for v in x]
    cb_g = [-fix(0.34414) * v + half for v in x]
    return np.array(cr_r + cb_b + cr_g + cb_g, dtype=np.int32)


class GpuPre:
    """Per input edge S: device coefficient tables + scratch, and launchers."""

    def __init__(self, sizes, batch, out=640, device="cuda:0"):
        import torch
        from supership.export_fused import pil_bilinear_coeffs

        self.torch = torch
        self.batch = batch
        self.out = out
        self.cuda = _Cuda()
        dev = torch.device(device)
        torch.zeros(1, device=dev)  # make sure the runtime created the primary context
        self.cuda.make_current(dev.index or 0)
        major, minor = torch.cuda.get_device_capability(device)
        self.funcs = self.cuda.load(self.cuda.compile(SRC, major * 10 + minor),
                                    ["yuv_hpass", "rgb_hpass", "vpass"])
        self.tab = torch.from_numpy(_ycc_tables()).to(dev)
        self.coef = {}
        for s in sizes:
            hi, hk = pil_bilinear_coeffs(s, out)
            self.coef[s] = (
                torch.from_numpy(hi.astype(np.int32)).to(dev).contiguous(),
                torch.from_numpy(hk.astype(np.int32)).to(dev).contiguous(),
                hi.shape[1],
            )
        smax = max(sizes)
        self.inter = torch.empty((batch, 3, smax, out), dtype=torch.uint8, device=dev)

    def run(self, kind, src, s, n, dst, stream):
        """src: device uint8 [batch, row] (YUV or RGB HWC rows), dst: uint8 [batch, out, out, 3]."""
        L, P, I, X = ctypes.c_longlong, ctypes.c_void_p, ctypes.c_int, None
        hidx, hk, taps = self.coef[s]
        out = self.out
        block = (128, 1, 1)
        gx = (out + 127) // 128
        stride = src.stride(0)
        if kind == "yuv":
            self.cuda.launch(self.funcs["yuv_hpass"], (gx, s, n), block, [
                (P, src.data_ptr()), (L, stride), (I, s), (I, out), (I, taps),
                (P, hidx.data_ptr()), (P, hk.data_ptr()), (P, self.tab.data_ptr()),
                (P, self.inter.data_ptr())], stream)
        else:
            self.cuda.launch(self.funcs["rgb_hpass"], (gx, s, n), block, [
                (P, src.data_ptr()), (L, stride), (I, s), (I, out), (I, taps),
                (P, hidx.data_ptr()), (P, hk.data_ptr()), (P, self.inter.data_ptr())], stream)
        # inter is laid out with row length `out` and S rows per channel for this s
        self.cuda.launch(self.funcs["vpass"], (gx, out, n), block, [
            (P, self.inter.data_ptr()), (I, s), (I, out), (I, taps),
            (P, hidx.data_ptr()), (P, hk.data_ptr()),
            (P, dst.data_ptr()), (L, dst.stride(0))], stream)
