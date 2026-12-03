/* Baseline grayscale JPEG encoder producing the same bytes as
 *   PIL.Image.save(path, "JPEG", quality=100, subsampling=0)
 * for mode "L" images with libjpeg-turbo: JFIF 1.01 header without density,
 * the quality-100 table (all ones), the IJG integer ("islow") forward DCT,
 * edge replication of partial blocks, and the standard Huffman tables of
 * ITU-T T.81 Annex K.  sctc/cli.py hands MINDTCT this JPEG because MINDTCT
 * cannot read TIFF or BMP; tests/test_fvc_parity.py checks byte equality.
 * Licensed under the Apache License, Version 2.0. */
#include <stdlib.h>
#include <string.h>

#include "sctc_fvc.h"

static const unsigned char DC_BITS[16] = {0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
static const unsigned char DC_VALS[12] = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b};
static const unsigned char AC_BITS[16] = {0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7d};
static const unsigned char AC_VALS[162] = {
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32,
    0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16,
    0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45,
    0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94,
    0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
    0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8,
    0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa};

static const int NATURAL_ORDER[64] = {
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55,
    62, 63};

typedef struct { unsigned code[256]; int size[256]; } HuffTable;

static void make_table(const unsigned char bits[16], const unsigned char *vals, HuffTable *t)
{
    int huffsize[257], p = 0, l, i, si, lastp;
    unsigned huffcode[257], code;
    memset(t, 0, sizeof(*t));
    for (l = 1; l <= 16; l++)
        for (i = 1; i <= bits[l - 1]; i++) huffsize[p++] = l;
    huffsize[p] = 0;
    lastp = p;
    code = 0; si = huffsize[0]; p = 0;
    while (huffsize[p]) {
        while (huffsize[p] == si) huffcode[p++] = code++;
        code <<= 1;
        si++;
    }
    for (p = 0; p < lastp; p++) { t->code[vals[p]] = huffcode[p]; t->size[vals[p]] = huffsize[p]; }
}

typedef struct { unsigned char *buf; size_t len, cap; uint32_t acc; int nbits; } Writer;

static void put_byte(Writer *w, unsigned char b)
{
    if (w->len == w->cap) {
        w->cap = w->cap ? 2 * w->cap : 65536;
        w->buf = (unsigned char *)realloc(w->buf, w->cap);
        if (!w->buf) abort();
    }
    w->buf[w->len++] = b;
}

static void put_bytes(Writer *w, const unsigned char *b, size_t n) { size_t i; for (i = 0; i < n; i++) put_byte(w, b[i]); }

static void emit_bits(Writer *w, unsigned code, int size)
{
    w->acc = (w->acc << size) | (code & ((1u << size) - 1u));
    w->nbits += size;
    while (w->nbits >= 8) {
        unsigned char c = (unsigned char)((w->acc >> (w->nbits - 8)) & 0xFF);
        put_byte(w, c);
        if (c == 0xFF) put_byte(w, 0x00);
        w->nbits -= 8;
    }
    w->acc &= (w->nbits ? ((1u << w->nbits) - 1u) : 0u);
}

/* IJG jfdctint.c (slow-but-accurate integer forward DCT); outputs scaled up by 8. */
#define CONST_BITS 13
#define PASS1_BITS 2
#define ONE ((int32_t)1)
#define DESCALE(x, n) (((x) + (ONE << ((n)-1))) >> (n))
#define FIX_0_298631336 ((int32_t)2446)
#define FIX_0_390180644 ((int32_t)3196)
#define FIX_0_541196100 ((int32_t)4433)
#define FIX_0_765366865 ((int32_t)6270)
#define FIX_0_899976223 ((int32_t)7373)
#define FIX_1_175875602 ((int32_t)9633)
#define FIX_1_501321110 ((int32_t)12299)
#define FIX_1_847759065 ((int32_t)15137)
#define FIX_1_961570560 ((int32_t)16069)
#define FIX_2_053119869 ((int32_t)16819)
#define FIX_2_562915447 ((int32_t)20995)
#define FIX_3_072711026 ((int32_t)25172)

static void fdct_islow(int32_t *data)
{
    int32_t tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7, tmp10, tmp11, tmp12, tmp13, z1, z2, z3, z4, z5;
    int32_t *p;
    int ctr;
    for (p = data, ctr = 0; ctr < 8; ctr++, p += 8) {
        tmp0 = p[0] + p[7]; tmp7 = p[0] - p[7];
        tmp1 = p[1] + p[6]; tmp6 = p[1] - p[6];
        tmp2 = p[2] + p[5]; tmp5 = p[2] - p[5];
        tmp3 = p[3] + p[4]; tmp4 = p[3] - p[4];
        tmp10 = tmp0 + tmp3; tmp13 = tmp0 - tmp3;
        tmp11 = tmp1 + tmp2; tmp12 = tmp1 - tmp2;
        p[0] = (tmp10 + tmp11) * (1 << PASS1_BITS);
        p[4] = (tmp10 - tmp11) * (1 << PASS1_BITS);
        z1 = (tmp12 + tmp13) * FIX_0_541196100;
        p[2] = DESCALE(z1 + tmp13 * FIX_0_765366865, CONST_BITS - PASS1_BITS);
        p[6] = DESCALE(z1 + tmp12 * (-FIX_1_847759065), CONST_BITS - PASS1_BITS);
        z1 = tmp4 + tmp7; z2 = tmp5 + tmp6; z3 = tmp4 + tmp6; z4 = tmp5 + tmp7;
        z5 = (z3 + z4) * FIX_1_175875602;
        tmp4 = tmp4 * FIX_0_298631336; tmp5 = tmp5 * FIX_2_053119869;
        tmp6 = tmp6 * FIX_3_072711026; tmp7 = tmp7 * FIX_1_501321110;
        z1 = z1 * (-FIX_0_899976223); z2 = z2 * (-FIX_2_562915447);
        z3 = z3 * (-FIX_1_961570560); z4 = z4 * (-FIX_0_390180644);
        z3 += z5; z4 += z5;
        p[7] = DESCALE(tmp4 + z1 + z3, CONST_BITS - PASS1_BITS);
        p[5] = DESCALE(tmp5 + z2 + z4, CONST_BITS - PASS1_BITS);
        p[3] = DESCALE(tmp6 + z2 + z3, CONST_BITS - PASS1_BITS);
        p[1] = DESCALE(tmp7 + z1 + z4, CONST_BITS - PASS1_BITS);
    }
    for (p = data, ctr = 0; ctr < 8; ctr++, p++) {
        tmp0 = p[0] + p[56]; tmp7 = p[0] - p[56];
        tmp1 = p[8] + p[48]; tmp6 = p[8] - p[48];
        tmp2 = p[16] + p[40]; tmp5 = p[16] - p[40];
        tmp3 = p[24] + p[32]; tmp4 = p[24] - p[32];
        tmp10 = tmp0 + tmp3; tmp13 = tmp0 - tmp3;
        tmp11 = tmp1 + tmp2; tmp12 = tmp1 - tmp2;
        p[0] = DESCALE(tmp10 + tmp11, PASS1_BITS);
        p[32] = DESCALE(tmp10 - tmp11, PASS1_BITS);
        z1 = (tmp12 + tmp13) * FIX_0_541196100;
        p[16] = DESCALE(z1 + tmp13 * FIX_0_765366865, CONST_BITS + PASS1_BITS);
        p[48] = DESCALE(z1 + tmp12 * (-FIX_1_847759065), CONST_BITS + PASS1_BITS);
        z1 = tmp4 + tmp7; z2 = tmp5 + tmp6; z3 = tmp4 + tmp6; z4 = tmp5 + tmp7;
        z5 = (z3 + z4) * FIX_1_175875602;
        tmp4 = tmp4 * FIX_0_298631336; tmp5 = tmp5 * FIX_2_053119869;
        tmp6 = tmp6 * FIX_3_072711026; tmp7 = tmp7 * FIX_1_501321110;
        z1 = z1 * (-FIX_0_899976223); z2 = z2 * (-FIX_2_562915447);
        z3 = z3 * (-FIX_1_961570560); z4 = z4 * (-FIX_0_390180644);
        z3 += z5; z4 += z5;
        p[56] = DESCALE(tmp4 + z1 + z3, CONST_BITS + PASS1_BITS);
        p[40] = DESCALE(tmp5 + z2 + z4, CONST_BITS + PASS1_BITS);
        p[24] = DESCALE(tmp6 + z2 + z3, CONST_BITS + PASS1_BITS);
        p[8] = DESCALE(tmp7 + z1 + z4, CONST_BITS + PASS1_BITS);
    }
}

/* quantization by the quality-100 table: divisor 1 x 8 with rounding to nearest, ties away from zero */
static int32_t quantize8(int32_t v) { return v < 0 ? -((-v + 4) >> 3) : (v + 4) >> 3; }

static int nbits_of(int32_t v) { int n = 0; while (v) { n++; v >>= 1; } return n; }

int encode_jpeg_q100(const unsigned char *pixels, int width, int height, unsigned char **out, size_t *outlen)
{
    static const unsigned char head[] = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00, 0x01, 0x01, 0x00,
                                         0x00, 0x01, 0x00, 0x01, 0x00, 0x00};
    HuffTable dc, ac;
    Writer w = {NULL, 0, 0, 0, 0};
    int32_t block[64], last_dc = 0;
    int bx, by, wb = (width + 7) / 8, hb = (height + 7) / 8, i;
    if (width <= 0 || height <= 0 || width > 65535 || height > 65535) return -1;
    make_table(DC_BITS, DC_VALS, &dc);
    make_table(AC_BITS, AC_VALS, &ac);
    put_bytes(&w, head, sizeof(head));
    put_byte(&w, 0xFF); put_byte(&w, 0xDB); put_byte(&w, 0x00); put_byte(&w, 0x43); put_byte(&w, 0x00);
    for (i = 0; i < 64; i++) put_byte(&w, 0x01);
    put_byte(&w, 0xFF); put_byte(&w, 0xC0); put_byte(&w, 0x00); put_byte(&w, 0x0B); put_byte(&w, 0x08);
    put_byte(&w, (unsigned char)(height >> 8)); put_byte(&w, (unsigned char)(height & 0xFF));
    put_byte(&w, (unsigned char)(width >> 8)); put_byte(&w, (unsigned char)(width & 0xFF));
    put_byte(&w, 0x01); put_byte(&w, 0x01); put_byte(&w, 0x11); put_byte(&w, 0x00);
    put_byte(&w, 0xFF); put_byte(&w, 0xC4); put_byte(&w, 0x00); put_byte(&w, 0x1F); put_byte(&w, 0x00);
    put_bytes(&w, DC_BITS, 16); put_bytes(&w, DC_VALS, 12);
    put_byte(&w, 0xFF); put_byte(&w, 0xC4); put_byte(&w, 0x00); put_byte(&w, 0xB5); put_byte(&w, 0x10);
    put_bytes(&w, AC_BITS, 16); put_bytes(&w, AC_VALS, 162);
    {
        static const unsigned char sos[] = {0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00};
        put_bytes(&w, sos, sizeof(sos));
    }
    for (by = 0; by < hb; by++)
        for (bx = 0; bx < wb; bx++) {
            int r, c, k, run = 0;
            int32_t diff, mag, coef;
            for (r = 0; r < 8; r++) {
                int y = by * 8 + r;
                if (y > height - 1) y = height - 1;
                for (c = 0; c < 8; c++) {
                    int x = bx * 8 + c;
                    if (x > width - 1) x = width - 1;
                    block[r * 8 + c] = (int32_t)pixels[(size_t)y * width + x] - 128;
                }
            }
            fdct_islow(block);
            for (k = 0; k < 64; k++) block[k] = quantize8(block[k]);
            diff = block[0] - last_dc;
            last_dc = block[0];
            mag = diff < 0 ? -diff : diff;
            {
                int nb = nbits_of(mag);
                emit_bits(&w, dc.code[nb], dc.size[nb]);
                if (nb) emit_bits(&w, (unsigned)(diff < 0 ? diff - 1 : diff), nb);
            }
            for (k = 1; k < 64; k++) {
                coef = block[NATURAL_ORDER[k]];
                if (coef == 0) { run++; continue; }
                while (run > 15) { emit_bits(&w, ac.code[0xF0], ac.size[0xF0]); run -= 16; }
                mag = coef < 0 ? -coef : coef;
                {
                    int nb = nbits_of(mag), sym = (run << 4) + nb;
                    emit_bits(&w, ac.code[sym], ac.size[sym]);
                    emit_bits(&w, (unsigned)(coef < 0 ? coef - 1 : coef), nb);
                }
                run = 0;
            }
            if (run > 0) emit_bits(&w, ac.code[0], ac.size[0]);
        }
    if (w.nbits > 0) emit_bits(&w, 0x7F, 7);    /* pad the last byte with one bits */
    w.nbits = 0; w.acc = 0;
    put_byte(&w, 0xFF); put_byte(&w, 0xD9);
    *out = w.buf; *outlen = w.len;
    return 0;
}
