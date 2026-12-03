/* MINDTCT output parsing and minutia selection: port of sctc/minutiae.py.
 * Licensed under the Apache License, Version 2.0. */
#include <ctype.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "sctc_fvc.h"

/* _theta_to_radians(theta, "auto"): degrees if |theta| > 2 pi, then modulo 2 pi. */
static double theta_to_radians(double theta)
{
    if (fabs(theta) > 2.0 * SCTC_PI) theta = theta * (SCTC_PI / 180.0);
    return py_mod(theta, 2.0 * SCTC_PI);
}

static int parse_double(const char *s, size_t len, double *out)
{
    char buf[64];
    char *end;
    if (len == 0 || len >= sizeof(buf)) return 0;
    memcpy(buf, s, len);
    buf[len] = '\0';
    *out = strtod(buf, &end);
    return end == buf + len && isfinite(*out);
}

/* parse_xyt: rows "x y theta quality" or "x y theta type quality"; returns count or -1. */
int parse_xyt(const char *text, RawMinutia *out, int capacity)
{
    int count = 0;
    const char *line = text;
    while (*line) {
        const char *end = strchr(line, '\n');
        size_t len = end ? (size_t)(end - line) : strlen(line);
        const char *p = line, *stop = line + len;
        const char *tok[5];
        size_t toklen[5];
        int ntok = 0;
        while (p < stop && isspace((unsigned char)*p)) p++;
        if (p < stop && *p != '#') {
            while (p < stop) {
                const char *s;
                while (p < stop && isspace((unsigned char)*p)) p++;
                if (p >= stop) break;
                s = p;
                while (p < stop && !isspace((unsigned char)*p)) p++;
                if (ntok < 5) { tok[ntok] = s; toklen[ntok] = (size_t)(p - s); }
                ntok++;
            }
            if (ntok >= 4) {
                double v[5];
                int k, used = ntok < 5 ? ntok : 5;
                for (k = 0; k < used; k++)
                    if (!parse_double(tok[k], toklen[k], &v[k])) return -1;
                if (count >= capacity) return -1;
                out[count].x = v[0];
                out[count].y = v[1];
                out[count].theta = theta_to_radians(v[2]);
                if (used >= 5) { out[count].type = v[3]; out[count].quality = v[4]; }
                else { out[count].type = 0.0; out[count].quality = v[3]; }
                count++;
            }
        }
        if (!end) break;
        line = end + 1;
    }
    return count;
}

static const char *skip_ws(const char *p) { while (*p && isspace((unsigned char)*p)) p++; return p; }

static const char *read_uint(const char *p, long *value)
{
    const char *s = p;
    long v = 0;
    while (*p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); p++; }
    if (p == s) return NULL;
    *value = v;
    return p;
}

/* One .min minutia line, regex  ^\s*\d+\s*:\s*(\d+)\s*,\s*(\d+)\s*:\s*\d+\s*:\s*[0-9.]+\s*:\s*(RIG|BIF)\s*:
 * (MULTILINE).  \s may also span line breaks, as in Python's re module. */
static int match_min_line(const char *p, long *x, long *y, int *kind)
{
    long dummy;
    const char *s;
    p = skip_ws(p);
    if (!(p = read_uint(p, &dummy))) return 0;
    p = skip_ws(p); if (*p++ != ':') return 0;
    p = skip_ws(p); if (!(p = read_uint(p, x))) return 0;
    p = skip_ws(p); if (*p++ != ',') return 0;
    p = skip_ws(p); if (!(p = read_uint(p, y))) return 0;
    p = skip_ws(p); if (*p++ != ':') return 0;
    p = skip_ws(p); if (!(p = read_uint(p, &dummy))) return 0;
    p = skip_ws(p); if (*p++ != ':') return 0;
    p = skip_ws(p); s = p;
    while ((*p >= '0' && *p <= '9') || *p == '.') p++;
    if (p == s) return 0;
    p = skip_ws(p); if (*p++ != ':') return 0;
    p = skip_ws(p);
    if (strncmp(p, "RIG", 3) == 0) *kind = 1;
    else if (strncmp(p, "BIF", 3) == 0) *kind = 2;
    else return 0;
    p += 3;
    p = skip_ws(p);
    return *p == ':';
}

typedef struct { long x, y; int kind; } MinKind;

/* add_types_from_min: RIG -> 1, BIF -> 2 by (x, height - y); unmatched rows get 0. Returns 0 on success. */
int add_types_from_min(RawMinutia *rows, int n, const char *text)
{
    const char *img, *p, *line;
    long width, height = -1;
    MinKind *kinds = NULL;
    int nk = 0, cap = 0, i, k;
    if (n == 0 || !text) return 0;
    /* regex search  Image\s*\(w,h\)\s*\d+\s+(\d+) */
    for (img = strstr(text, "Image"); img; img = strstr(img + 1, "Image")) {
        p = skip_ws(img + 5);
        if (strncmp(p, "(w,h)", 5) != 0) continue;
        p = skip_ws(p + 5);
        if (!(p = read_uint(p, &width))) continue;
        if (!isspace((unsigned char)*p)) continue;
        p = skip_ws(p);
        if (!read_uint(p, &height)) continue;
        break;
    }
    if (height < 0) return 0;          /* rows keep the types parsed from .xyt */
    for (line = text; line; line = strchr(line, '\n') ? strchr(line, '\n') + 1 : NULL) {
        long x, y;
        int kind;
        if (match_min_line(line, &x, &y, &kind)) {
            if (nk == cap) {
                cap = cap ? 2 * cap : 128;
                kinds = (MinKind *)realloc(kinds, sizeof(MinKind) * (size_t)cap);
                if (!kinds) return -1;
            }
            kinds[nk].x = x; kinds[nk].y = height - y; kinds[nk].kind = kind; nk++;
        }
        if (!*line) break;
    }
    for (i = 0; i < n; i++) {
        long rx = (long)nearbyint(rows[i].x), ry = (long)nearbyint(rows[i].y);
        double value = 0.0;
        for (k = nk - 1; k >= 0; k--)       /* the last duplicate wins, as in a dict comprehension */
            if (kinds[k].x == rx && kinds[k].y == ry) { value = (double)kinds[k].kind; break; }
        rows[i].type = value;
    }
    free(kinds);
    return 0;
}

/* select_minutiae: quality order, greedy de-duplication, quality floor (relaxed to 12), at most 80. */
int select_minutiae(const RawMinutia *in, int n, double min_quality, double dedup_radius, RawMinutia *out)
{
    int *order, i, j, nd = 0, nq = 0, keep, limit;
    double *q;
    RawMinutia *dedup;
    if (n <= 0) return 0;
    order = (int *)malloc(sizeof(int) * (size_t)n);
    q = (double *)malloc(sizeof(double) * (size_t)n);
    dedup = (RawMinutia *)malloc(sizeof(RawMinutia) * (size_t)n);
    if (!order || !q || !dedup) abort();
    for (i = 0; i < n; i++) q[i] = in[i].quality;
    argsort_desc_reversed(q, n, order);
    for (i = 0; i < n; i++) {
        const RawMinutia *row = &in[order[i]];
        int close = 0;
        for (j = 0; j < nd && !close; j++) {
            double dx = dedup[j].x - row->x, dy = dedup[j].y - row->y;
            if (sqrt(dx * dx + dy * dy) < dedup_radius) close = 1;
        }
        if (!close) dedup[nd++] = *row;
    }
    for (i = 0; i < nd; i++) if (dedup[i].quality >= min_quality) nq++;
    limit = PREFERRED_MINUTIAE < nd ? PREFERRED_MINUTIAE : nd;
    if (nq < limit) {
        keep = PREFERRED_MINUTIAE > nq ? PREFERRED_MINUTIAE : nq;
        if (keep > nd) keep = nd;
        if (keep > SCTC_MAX_MINUTIAE) keep = SCTC_MAX_MINUTIAE;
        for (i = 0; i < keep; i++) out[i] = dedup[i];
        nq = keep;
    } else {
        int m = 0;
        for (i = 0; i < nd && m < SCTC_MAX_MINUTIAE; i++)
            if (dedup[i].quality >= min_quality) out[m++] = dedup[i];
        nq = m;
    }
    free(order); free(q); free(dedup);
    return nq;
}
