/* Uncompressed TIFF and BMP readers producing the 8-bit grayscale image that
 * PIL.Image.open(path).convert("L") produces, with the resolution rule of
 * sctc/cli.py (500 dpi unless the file declares 100-2000 dpi).
 * Supported: TIFF without compression (8-bit gray, 8-bit palette, 24-bit RGB,
 * chunky), BMP with BI_RGB (8-bit palette, 24-bit, 32-bit).  Anything else is
 * rejected, so enrollment fails closed.
 * Licensed under the Apache License, Version 2.0. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sctc_fvc.h"

/* Pillow's ITU-R 601-2 luma: L = (R*19595 + G*38470 + B*7471 + 0x8000) >> 16 */
static unsigned char luma(unsigned r, unsigned g, unsigned b)
{
    return (unsigned char)((r * 19595u + g * 38470u + b * 7471u + 0x8000u) >> 16);
}

static double dpi_rule(int has_dpi, double dpi)
{
    return (has_dpi && dpi >= 100.0 && dpi <= 2000.0) ? dpi : TARGET_DPI;
}

/* ------------------------------------------------------------------ TIFF */
typedef struct { const unsigned char *d; size_t len; int le; } Tiff;

static int rd16(const Tiff *t, size_t o, unsigned *v)
{
    if (o + 2 > t->len) return 0;
    *v = t->le ? (unsigned)(t->d[o] | (t->d[o + 1] << 8)) : (unsigned)((t->d[o] << 8) | t->d[o + 1]);
    return 1;
}

static int rd32(const Tiff *t, size_t o, uint32_t *v)
{
    if (o + 4 > t->len) return 0;
    if (t->le) *v = (uint32_t)t->d[o] | ((uint32_t)t->d[o + 1] << 8) | ((uint32_t)t->d[o + 2] << 16) | ((uint32_t)t->d[o + 3] << 24);
    else *v = ((uint32_t)t->d[o] << 24) | ((uint32_t)t->d[o + 1] << 16) | ((uint32_t)t->d[o + 2] << 8) | (uint32_t)t->d[o + 3];
    return 1;
}

typedef struct { unsigned tag, type; uint32_t count, value_offset; size_t entry; } IfdEntry;

static size_t type_size(unsigned type)
{
    switch (type) { case 1: case 2: case 6: case 7: return 1; case 3: case 8: return 2;
                    case 4: case 9: case 11: return 4; case 5: case 10: case 12: return 8; default: return 0; }
}

/* value i of an integer entry (BYTE, SHORT or LONG) */
static int entry_uint(const Tiff *t, const IfdEntry *e, uint32_t i, uint32_t *v)
{
    size_t size = type_size(e->type), base;
    unsigned s;
    if (i >= e->count || (e->type != 1 && e->type != 3 && e->type != 4)) return 0;
    base = (size * e->count <= 4) ? e->entry + 8 : e->value_offset;
    if (e->type == 1) { if (base + i >= t->len) return 0; *v = t->d[base + i]; return 1; }
    if (e->type == 3) { if (!rd16(t, base + 2 * (size_t)i, &s)) return 0; *v = s; return 1; }
    return rd32(t, base + 4 * (size_t)i, v);
}

static int entry_rational(const Tiff *t, const IfdEntry *e, double *v)
{
    uint32_t num, den;
    if (e->type != 5 || e->count < 1) return 0;
    if (!rd32(t, e->value_offset, &num) || !rd32(t, e->value_offset + 4, &den) || den == 0) return 0;
    *v = (double)num / (double)den;
    return 1;
}

static int load_tiff(const unsigned char *data, size_t len, unsigned char **pix, int *w, int *h, double *dpi,
                     char *err, size_t errlen)
{
    Tiff t;
    uint32_t ifd, width = 0, height = 0, bits = 1, comp = 1, photo = 99, spp = 1, rps = 0xFFFFFFFFu, planar = 1, v;
    unsigned n, k, unit = 0;
    int have_unit = 0, have_xres = 0, have_yres = 0;
    double xres = 0, yres = 0;
    IfdEntry offsets = {0}, counts = {0}, cmap = {0};
    unsigned char *raw = NULL, *out;
    size_t need, got = 0, i, npix;
    t.d = data; t.len = len;
    if (len < 8) { snprintf(err, errlen, "short_tiff"); return -1; }
    if (data[0] == 'I' && data[1] == 'I') t.le = 1;
    else if (data[0] == 'M' && data[1] == 'M') t.le = 0;
    else { snprintf(err, errlen, "not_tiff"); return -1; }
    if (!rd16(&t, 2, &n) || n != 42 || !rd32(&t, 4, &ifd) || !rd16(&t, ifd, &n)) { snprintf(err, errlen, "bad_tiff"); return -1; }
    for (k = 0; k < n; k++) {
        IfdEntry e;
        size_t o = (size_t)ifd + 2 + 12 * (size_t)k;
        if (!rd16(&t, o, &e.tag) || !rd16(&t, o + 2, &e.type) || !rd32(&t, o + 4, &e.count) || !rd32(&t, o + 8, &e.value_offset)) {
            snprintf(err, errlen, "bad_tiff_ifd"); return -1;
        }
        e.entry = o;
        switch (e.tag) {
        case 256: if (entry_uint(&t, &e, 0, &width)) break; snprintf(err, errlen, "bad_width"); return -1;
        case 257: if (entry_uint(&t, &e, 0, &height)) break; snprintf(err, errlen, "bad_height"); return -1;
        case 258: if (!entry_uint(&t, &e, 0, &bits)) bits = 0;
                  for (i = 1; i < e.count; i++) if (!entry_uint(&t, &e, (uint32_t)i, &v) || v != bits) bits = 0;
                  break;
        case 259: entry_uint(&t, &e, 0, &comp); break;
        case 262: entry_uint(&t, &e, 0, &photo); break;
        case 273: offsets = e; break;
        case 277: entry_uint(&t, &e, 0, &spp); break;
        case 278: entry_uint(&t, &e, 0, &rps); break;
        case 279: counts = e; break;
        case 282: have_xres = entry_rational(&t, &e, &xres); break;
        case 283: have_yres = entry_rational(&t, &e, &yres); break;
        case 284: entry_uint(&t, &e, 0, &planar); break;
        case 296: if (entry_uint(&t, &e, 0, &v)) { unit = v; have_unit = 1; } break;
        case 320: cmap = e; break;
        default: break;
        }
    }
    (void)rps;
    if (comp != 1 || bits != 8 || width == 0 || height == 0 || width > 4096 || height > 4096 || planar != 1
        || offsets.count == 0 || offsets.count != counts.count) {
        snprintf(err, errlen, "unsupported_tiff"); return -1;
    }
    if (!((spp == 1 && (photo == 0 || photo == 1 || photo == 3)) || (spp == 3 && photo == 2))) {
        snprintf(err, errlen, "unsupported_tiff_photometric"); return -1;
    }
    npix = (size_t)width * height;
    need = npix * spp;
    raw = (unsigned char *)malloc(need);
    if (!raw) abort();
    for (i = 0; i < offsets.count && got < need; i++) {
        uint32_t off, cnt;
        size_t take;
        if (!entry_uint(&t, &offsets, (uint32_t)i, &off) || !entry_uint(&t, &counts, (uint32_t)i, &cnt)
            || (size_t)off + cnt > len) { free(raw); snprintf(err, errlen, "bad_tiff_strip"); return -1; }
        take = cnt < need - got ? cnt : need - got;
        memcpy(raw + got, data + off, take);
        got += take;
    }
    if (got < need) { free(raw); snprintf(err, errlen, "truncated_tiff"); return -1; }
    out = (unsigned char *)malloc(npix);
    if (!out) abort();
    if (spp == 3) {
        for (i = 0; i < npix; i++) out[i] = luma(raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]);
    } else if (photo == 3) {
        unsigned char lut[256];
        if (cmap.type != 3 || cmap.count != 3 * 256) { free(raw); free(out); snprintf(err, errlen, "bad_colormap"); return -1; }
        for (k = 0; k < 256; k++) {
            uint32_t r, g, b;
            entry_uint(&t, &cmap, k, &r); entry_uint(&t, &cmap, 256 + k, &g); entry_uint(&t, &cmap, 512 + k, &b);
            lut[k] = luma(r / 256, g / 256, b / 256);
        }
        for (i = 0; i < npix; i++) out[i] = lut[raw[i]];
    } else if (photo == 0) {
        for (i = 0; i < npix; i++) out[i] = (unsigned char)(255 - raw[i]);
    } else {
        memcpy(out, raw, npix);
    }
    free(raw);
    /* Pillow: dpi from XResolution for unit 2 (inch) or no unit tag, x 2.54 for unit 3 (cm) */
    *dpi = TARGET_DPI;
    if (have_xres && have_yres) {
        if (!have_unit || unit == 2) *dpi = dpi_rule(1, xres);
        else if (unit == 3) *dpi = dpi_rule(1, xres * 2.54);
    }
    *pix = out; *w = (int)width; *h = (int)height;
    return 0;
}

/* ------------------------------------------------------------------ BMP */
static uint32_t le32(const unsigned char *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }
static unsigned le16(const unsigned char *p) { return (unsigned)(p[0] | (p[1] << 8)); }

static int load_bmp(const unsigned char *d, size_t len, unsigned char **pix, int *w, int *h, double *dpi,
                    char *err, size_t errlen)
{
    uint32_t off, hsize, comp, colors;
    int32_t width, height;
    unsigned bpp;
    int top_down, x, y;
    size_t stride, palette_off;
    unsigned char lut[256], *out;
    if (len < 26 || d[0] != 'B' || d[1] != 'M') { snprintf(err, errlen, "not_bmp"); return -1; }
    off = le32(d + 10);
    hsize = le32(d + 14);
    if (hsize < 40 || len < 14 + (size_t)hsize) { snprintf(err, errlen, "unsupported_bmp_header"); return -1; }
    width = (int32_t)le32(d + 18);
    height = (int32_t)le32(d + 22);
    bpp = le16(d + 28);
    comp = le32(d + 30);
    colors = le32(d + 46);
    top_down = height < 0;
    if (height < 0) height = -height;
    if (width <= 0 || height <= 0 || width > 4096 || height > 4096 || comp != 0 || (bpp != 8 && bpp != 24 && bpp != 32)) {
        snprintf(err, errlen, "unsupported_bmp"); return -1;
    }
    stride = (((size_t)width * bpp + 31) / 32) * 4;
    if ((size_t)off + stride * (size_t)height > len) { snprintf(err, errlen, "truncated_bmp"); return -1; }
    if (bpp == 8) {
        uint32_t k, n = colors ? colors : 256;
        palette_off = 14 + (size_t)hsize;
        if (n > 256 || palette_off + 4 * (size_t)n > off) { snprintf(err, errlen, "bad_bmp_palette"); return -1; }
        memset(lut, 0, sizeof(lut));
        for (k = 0; k < n; k++) {
            const unsigned char *e = d + palette_off + 4 * (size_t)k;   /* B, G, R, reserved */
            lut[k] = luma(e[2], e[1], e[0]);
        }
    }
    out = (unsigned char *)malloc((size_t)width * height);
    if (!out) abort();
    for (y = 0; y < height; y++) {
        const unsigned char *row = d + off + stride * (size_t)(top_down ? y : height - 1 - y);
        for (x = 0; x < width; x++) {
            unsigned char v;
            if (bpp == 8) v = lut[row[x]];
            else { const unsigned char *px = row + (size_t)x * (bpp / 8); v = luma(px[2], px[1], px[0]); }
            out[(size_t)y * width + x] = v;
        }
    }
    /* Pillow: dpi = pixels-per-metre / 39.3701 */
    *dpi = dpi_rule(1, (double)(int32_t)le32(d + 38) / 39.3701);
    *pix = out; *w = width; *h = height;
    return 0;
}

int load_gray_image(const unsigned char *data, size_t len, unsigned char **pixels, int *width, int *height,
                    double *dpi, char *err, size_t errlen)
{
    if (len >= 2 && data[0] == 'B' && data[1] == 'M') return load_bmp(data, len, pixels, width, height, dpi, err, errlen);
    if (len >= 4 && ((data[0] == 'I' && data[1] == 'I') || (data[0] == 'M' && data[1] == 'M')))
        return load_tiff(data, len, pixels, width, height, dpi, err, errlen);
    snprintf(err, errlen, "unsupported_image_format");
    return -1;
}
