// Huffman-only JPEG decode: entropy-decode with libjpeg(-turbo) but replace the IDCT with a
// copy of the quantized coefficient block into a caller buffer. The GPU later performs the
// exact ISLOW dequantization + IDCT (bit-exact port of jidctint.c), fancy upsampling and
// color conversion. Only baseline (non-progressive) 3-component 4:2:0 images are handled;
// callers fall back to the regular decoder otherwise.
//
// Output layout (int16):   [0..3]   magic 0x5343, width, height, 0
//                          [64..255] quant tables (natural order) for Y, Cb, Cr
//                          [256 ..)  Y blocks (H/8 x W/8 x 64), Cb blocks, Cr blocks
#include <setjmp.h>
#include <stdio.h>
#include <string.h>
#include "jpeglib.h"

typedef void (*idct_fn)(j_decompress_ptr, jpeg_component_info *, JCOEFPTR, JSAMPARRAY, JDIMENSION);
struct ss_inverse_dct {  // mirrors struct jpeg_inverse_dct (libjpeg-turbo 3.x jpegint.h)
    void (*start_pass)(j_decompress_ptr);
    idct_fn inverse_DCT[MAX_COMPONENTS];
    void *inverse_DCT_12[MAX_COMPONENTS];
};

struct err_mgr { struct jpeg_error_mgr pub; jmp_buf jb; };
static void on_error(j_common_ptr c) { longjmp(((struct err_mgr *)c->err)->jb, 1); }
static void on_message(j_common_ptr c, int level) { (void)c; (void)level; }

static __thread struct jpeg_decompress_struct cinfo;
static __thread struct err_mgr jerr;
static __thread int ready = 0;

// per-call state used by the copy hook
static __thread short *g_planes[3];
static __thread int g_bw[3];
static __thread int g_imcu;
static __thread JSAMPROW g_rows[3][16];
static __thread JSAMPLE g_dummy[3][16][1024 + 64];

static void copy_block(j_decompress_ptr c, jpeg_component_info *comp, JCOEFPTR block,
                       JSAMPARRAY out, JDIMENSION col) {
    (void)c;
    int ci = comp->component_index;
    int yoff = (int)(out - g_rows[ci]) / DCTSIZE;
    int by = g_imcu * comp->v_samp_factor + yoff;
    int bx = (int)col / DCTSIZE;
    memcpy(g_planes[ci] + ((size_t)by * g_bw[ci] + bx) * 64, block, 64 * sizeof(short));
}

// Returns 0 on success, 1 when the image is not eligible (caller falls back), -1 on error.
int ss_decode_coef(const unsigned char *data, unsigned long size, short *dst, size_t capacity,
                   int *out_w, int *out_h) {
    if (sizeof(JCOEF) != sizeof(short)) return 1;
    if (!ready) {
        cinfo.err = jpeg_std_error(&jerr.pub);
        jerr.pub.error_exit = on_error;
        jerr.pub.emit_message = on_message;
        jpeg_create_decompress(&cinfo);
        ready = 1;
    }
    if (setjmp(jerr.jb)) {
        jpeg_abort_decompress(&cinfo);
        return -1;
    }
    jpeg_mem_src(&cinfo, data, size);
    jpeg_read_header(&cinfo, TRUE);
    int w = cinfo.image_width, h = cinfo.image_height;
    *out_w = w;
    *out_h = h;
    if (cinfo.progressive_mode || cinfo.arith_code || cinfo.num_components != 3 ||
        cinfo.jpeg_color_space != JCS_YCbCr || cinfo.data_precision != 8 ||
        cinfo.comp_info[0].h_samp_factor != 2 || cinfo.comp_info[0].v_samp_factor != 2 ||
        cinfo.comp_info[1].h_samp_factor != 1 || cinfo.comp_info[1].v_samp_factor != 1 ||
        cinfo.comp_info[2].h_samp_factor != 1 || cinfo.comp_info[2].v_samp_factor != 1 ||
        (w % 16) || (h % 16) || w > 1024) {
        jpeg_abort_decompress(&cinfo);
        return 1;
    }
    size_t need = 256 * sizeof(short) + (size_t)w * h * 3 / 2 * sizeof(short);
    if (need > capacity) {
        jpeg_abort_decompress(&cinfo);
        return 1;
    }
    cinfo.raw_data_out = TRUE;
    cinfo.dct_method = JDCT_ISLOW;
    cinfo.do_fancy_upsampling = TRUE;
    jpeg_start_decompress(&cinfo);
    dst[0] = 0x5343; dst[1] = (short)w; dst[2] = (short)h; dst[3] = 0;
    for (int ci = 0; ci < 3; ci++) {
        JQUANT_TBL *q = cinfo.comp_info[ci].quant_table;
        for (int k = 0; k < 64; k++) dst[64 + ci * 64 + k] = q ? (short)q->quantval[k] : 0;
    }
    g_bw[0] = w / 8; g_bw[1] = g_bw[2] = w / 16;
    g_planes[0] = dst + 256;
    g_planes[1] = g_planes[0] + (size_t)(w / 8) * (h / 8) * 64;
    g_planes[2] = g_planes[1] + (size_t)(w / 16) * (h / 16) * 64;
    struct ss_inverse_dct *idct = (struct ss_inverse_dct *)cinfo.idct;
    for (int ci = 0; ci < 3; ci++) idct->inverse_DCT[ci] = copy_block;
    for (int ci = 0; ci < 3; ci++)
        for (int r = 0; r < 16; r++) g_rows[ci][r] = g_dummy[ci][r];
    JSAMPARRAY planes[3] = {g_rows[0], g_rows[1], g_rows[2]};
    g_imcu = 0;
    while (cinfo.output_scanline < cinfo.output_height) {
        if (jpeg_read_raw_data(&cinfo, planes, 16) == 0) break;
        g_imcu++;
    }
    jpeg_finish_decompress(&cinfo);
    return 0;
}
