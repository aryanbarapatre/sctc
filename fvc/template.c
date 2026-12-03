/* Template operator and template file: port of sctc/descriptor/template.py and sctc/verify.py.
 * Licensed under the Apache License, Version 2.0. */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "sctc_fvc.h"

/* sqrt(10): per-axis displacement s.d. sqrt(2 s^2 / 5) = 2 px (DescriptorParams.atom_radius) */
#define ATOM_RADIUS_SQ 10.0

void ghost_template(Template *t, const char *reason)
{
    memset(t, 0, sizeof(*t));
    t->dpi = TARGET_DPI;
    snprintf(t->failure, sizeof(t->failure), "%s", reason && *reason ? reason : "invalid");
}

int template_valid(const Template *t) { return t->failure[0] == '\0' && t->n > 0; }

/* build_template: second selection pass, rescaling to 500 dpi, quality normalisation and RCH rows. */
void build_template(const RawMinutia *records, int n, double source_dpi, Template *t)
{
    static RawMinutia filtered[SCTC_MAX_MINUTIAE];
    double scale_quality = 1.0, maxq = -INFINITY, scale, qmax = -INFINITY;
    int i, m;
    memset(t, 0, sizeof(*t));
    t->dpi = source_dpi;
    for (i = 0; i < n; i++) if (records[i].quality > maxq) maxq = records[i].quality;
    if (n > 0 && maxq > 1.0) scale_quality = 100.0;
    m = select_minutiae(records, n, MIN_QUALITY * scale_quality, DEDUP_RADIUS * source_dpi / TARGET_DPI, filtered);
    scale = TARGET_DPI / source_dpi;
    for (i = 0; i < m; i++) if (filtered[i].quality > qmax) qmax = filtered[i].quality;
    for (i = 0; i < m; i++) {
        double qv = filtered[i].quality;
        t->x[i] = filtered[i].x * scale;
        t->y[i] = filtered[i].y * scale;
        t->theta[i] = mod_2pi(filtered[i].theta);
        if (qmax > 1.0) qv = qv / 100.0;
        if (isnan(qv)) qv = 0.0;
        t->quality[i] = qv < 0.0 ? 0.0 : (qv > 1.0 ? 1.0 : qv);
        t->type[i] = filtered[i].type;
    }
    t->n = m;
    if (m < MIN_MINUTIAE) snprintf(t->failure, sizeof(t->failure), "insufficient_minutiae:%d<%d", m, MIN_MINUTIAE);
    minutia_moments(t->x, t->y, t->theta, t->quality, m, sqrt(ATOM_RADIUS_SQ), t->g);
}

/* ---------------------------------------------------------------- template file (big-endian) */
static void put_f8(unsigned char *p, double v)
{
    uint64_t u;
    int k;
    memcpy(&u, &v, 8);
    for (k = 7; k >= 0; k--) { p[k] = (unsigned char)(u & 0xFF); u >>= 8; }
}

static double get_f8(const unsigned char *p)
{
    uint64_t u = 0;
    double v;
    int k;
    for (k = 0; k < 8; k++) u = (u << 8) | p[k];
    memcpy(&v, &u, 8);
    return v;
}

int encode_template(const Template *t, unsigned char *buf, size_t cap, size_t *len)
{
    size_t pos = 0, flen = strlen(t->failure), need;
    size_t ls = strlen(TEMPLATE_SCHEMA), la = strlen(ALGORITHM_ID);
    int i, k;
    need = 4 + 1 + ls + 1 + la + 8 + 2 + flen + 2 + (size_t)t->n * (5 + SCTC_DIM) * 8;
    if (need > cap || flen > 65535 || t->n < 0 || t->n > SCTC_MAX_MINUTIAE) return -1;
    memcpy(buf, TEMPLATE_MAGIC, 4); pos = 4;
    buf[pos++] = (unsigned char)ls; memcpy(buf + pos, TEMPLATE_SCHEMA, ls); pos += ls;
    buf[pos++] = (unsigned char)la; memcpy(buf + pos, ALGORITHM_ID, la); pos += la;
    put_f8(buf + pos, t->dpi); pos += 8;
    buf[pos++] = (unsigned char)(flen >> 8); buf[pos++] = (unsigned char)(flen & 0xFF);
    memcpy(buf + pos, t->failure, flen); pos += flen;
    buf[pos++] = (unsigned char)(t->n >> 8); buf[pos++] = (unsigned char)(t->n & 0xFF);
    for (i = 0; i < t->n; i++) {
        put_f8(buf + pos, t->x[i]); pos += 8;
        put_f8(buf + pos, t->y[i]); pos += 8;
        put_f8(buf + pos, t->theta[i]); pos += 8;
        put_f8(buf + pos, t->type[i]); pos += 8;
        put_f8(buf + pos, t->quality[i]); pos += 8;
        for (k = 0; k < SCTC_DIM; k++) { put_f8(buf + pos, t->g[i][k]); pos += 8; }
    }
    *len = pos;
    return 0;
}

/* decode_template: the checks of sctc.verify.decode_template; returns 0 on success. */
int decode_template(const unsigned char *buf, size_t len, Template *t)
{
    size_t pos = 4, size, flen, count, i, k;
    const char *expected[2] = {TEMPLATE_SCHEMA, ALGORITHM_ID};
    memset(t, 0, sizeof(*t));
    if (len > MAX_TEMPLATE_BYTES || len < 4 || memcmp(buf, TEMPLATE_MAGIC, 4) != 0) return -1;
    for (i = 0; i < 2; i++) {
        if (pos >= len) return -1;
        size = buf[pos];
        if (pos + 1 + size > len || size != strlen(expected[i]) || memcmp(buf + pos + 1, expected[i], size) != 0)
            return -1;
        pos += 1 + size;
    }
    if (pos + 10 > len) return -1;
    t->dpi = get_f8(buf + pos); pos += 8;
    flen = ((size_t)buf[pos] << 8) | buf[pos + 1]; pos += 2;
    if (pos + flen + 2 > len || flen >= sizeof(t->failure)) return -1;
    memcpy(t->failure, buf + pos, flen); t->failure[flen] = '\0'; pos += flen;
    if (memchr(t->failure, '\0', flen)) return -1;
    count = ((size_t)buf[pos] << 8) | buf[pos + 1]; pos += 2;
    if (count > SCTC_MAX_MINUTIAE || len != pos + count * (5 + SCTC_DIM) * 8) return -1;
    if (!isfinite(t->dpi)) return -1;
    for (i = 0; i < count; i++) {
        t->x[i] = get_f8(buf + pos); pos += 8;
        t->y[i] = get_f8(buf + pos); pos += 8;
        t->theta[i] = get_f8(buf + pos); pos += 8;
        t->type[i] = get_f8(buf + pos); pos += 8;
        t->quality[i] = get_f8(buf + pos); pos += 8;
        for (k = 0; k < SCTC_DIM; k++) { t->g[i][k] = get_f8(buf + pos); pos += 8; }
        if (!isfinite(t->x[i]) || !isfinite(t->y[i]) || !isfinite(t->theta[i]) || !isfinite(t->type[i])
            || !isfinite(t->quality[i]) || t->quality[i] < 0.0 || t->quality[i] > 1.0) return -1;
        for (k = 0; k < SCTC_DIM; k++) if (!isfinite(t->g[i][k])) return -1;
    }
    t->n = (int)count;
    return 0;
}
