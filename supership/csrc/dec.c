// JPEG decode straight into a caller-provided buffer (shared ring slot) with libjpeg-turbo 3.
// Default libjpeg-turbo settings (ISLOW DCT, fancy upsampling) give the same RGB pixels as
// PIL's Image.convert("RGB"), which is what the baseline uses.
#include <stddef.h>
#include <turbojpeg.h>

static tjhandle handle = NULL;

static int ensure(void) {
    if (!handle) handle = tj3Init(TJINIT_DECOMPRESS);
    return handle ? 0 : -1;
}

// Reads the header. Returns 0 and fills width/height/subsampling, or -1.
int ss_header(const unsigned char *data, size_t size, int *width, int *height, int *subsamp) {
    if (ensure()) return -1;
    if (tj3DecompressHeader(handle, data, size)) return -1;
    *width = tj3Get(handle, TJPARAM_JPEGWIDTH);
    *height = tj3Get(handle, TJPARAM_JPEGHEIGHT);
    *subsamp = tj3Get(handle, TJPARAM_SUBSAMP);
    return 0;
}

// Decodes to packed RGB at scale num/denom into dst (capacity bytes). Returns 0 or -1.
int ss_decode_rgb(const unsigned char *data, size_t size, int num, int denom,
                  unsigned char *dst, size_t capacity, int *out_w, int *out_h) {
    if (ensure()) return -1;
    if (tj3DecompressHeader(handle, data, size)) return -1;
    int w = tj3Get(handle, TJPARAM_JPEGWIDTH), h = tj3Get(handle, TJPARAM_JPEGHEIGHT);
    tjscalingfactor sf = {num, denom};
    if (tj3SetScalingFactor(handle, sf)) return -1;
    int sw = TJSCALED(w, sf), sh = TJSCALED(h, sf);
    if ((size_t)sw * sh * 3 > capacity) return -2;
    if (tj3Decompress8(handle, data, size, dst, 0, TJPF_RGB)) {
        // Warnings (e.g. corrupt data) still produce an image; only hard errors fail.
        if (tj3GetErrorCode(handle) == TJERR_FATAL) return -1;
    }
    *out_w = sw;
    *out_h = sh;
    return 0;
}

// Decodes to planar YUV (no chroma upsampling, no color conversion). Planes are packed
// back to back without padding (align 1). Returns 0 or -1.
int ss_decode_yuv(const unsigned char *data, size_t size, unsigned char *dst, size_t capacity,
                  int *out_w, int *out_h, int *subsamp) {
    if (ensure()) return -1;
    if (tj3DecompressHeader(handle, data, size)) return -1;
    int w = tj3Get(handle, TJPARAM_JPEGWIDTH), h = tj3Get(handle, TJPARAM_JPEGHEIGHT);
    int ss = tj3Get(handle, TJPARAM_SUBSAMP);
    tjscalingfactor sf = {1, 1};
    tj3SetScalingFactor(handle, sf);
    size_t need = tj3YUVBufSize(w, 1, h, ss);
    if (need > capacity) return -2;
    if (tj3DecompressToYUV8(handle, data, size, dst, 1)) {
        if (tj3GetErrorCode(handle) == TJERR_FATAL) return -1;
    }
    *out_w = w;
    *out_h = h;
    *subsamp = ss;
    return 0;
}
