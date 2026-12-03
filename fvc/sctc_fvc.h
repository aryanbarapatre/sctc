/*
 * SCTC verification route in C: single-impression templates and one-to-one
 * similarity, a line-by-line port of sctc/minutiae.py, sctc/descriptor/rch.py,
 * sctc/descriptor/template.py, sctc/matching/ and sctc/verify.py.
 *
 * Every constant below equals the value in sctc/config.py; the equation
 * numbers refer to the SCTC paper.  Floating-point reductions follow NumPy's
 * order where it is known (pairwise sums along a contiguous axis, sequential
 * sums along axis 0) so that results agree with the Python reference to
 * rounding level; tests/test_fvc_parity.py measures the agreement.
 *
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef SCTC_FVC_H
#define SCTC_FVC_H

#include <stddef.h>
#include <stdint.h>

#define SCTC_PI 3.141592653589793238462643383279502884
#define SCTC_DIM 48
#define SCTC_MAX_MINUTIAE 80
#define SCTC_MAX_RAW 4096

/* Minutia selection (MinutiaParams). */
#define MIN_QUALITY 0.2
#define MIN_MINUTIAE 8
#define PREFERRED_MINUTIAE 12
#define TARGET_DPI 500.0
#define DEDUP_RADIUS 3.0

/* Descriptor (DescriptorParams), Eqs. (1)-(8). */
#define NEIGHBORHOOD_K 12
#define NEIGHBORHOOD_RADIUS 80.0
#define RADIAL_SIGMA 0.18

/* Template file (sctc/verify.py). */
#define TEMPLATE_MAGIC "SCTV"
#define TEMPLATE_SCHEMA "sctc-template-1"
#define ALGORITHM_ID "sctc-1"
#define MAX_TEMPLATE_BYTES 1000000

typedef struct {
    double x, y, theta, type, quality;
} RawMinutia;

typedef struct {
    int n;                       /* number of minutiae */
    double dpi;                  /* source resolution */
    char failure[256];           /* empty when valid */
    double x[SCTC_MAX_MINUTIAE], y[SCTC_MAX_MINUTIAE], theta[SCTC_MAX_MINUTIAE];
    double type[SCTC_MAX_MINUTIAE], quality[SCTC_MAX_MINUTIAE];
    double g[SCTC_MAX_MINUTIAE][SCTC_DIM];
} Template;

typedef struct {
    double score, node, edge;
    double rotation, tx, ty;
    int npairs;
    int pairs[SCTC_MAX_MINUTIAE][2];
} MatchResult;

/* numeric.c */
double py_mod(double a, double b);
double wrap_angle(double a);
double mod_2pi(double a);
double pairwise_sum(const double *a, size_t n, size_t stride);
void stable_argsort(const double *keys, int n, int *order);           /* ascending, ties by index */
void argsort_desc_reversed(const double *keys, int n, int *order);    /* numpy argsort(kind=mergesort)[::-1] */
typedef int (*cmp_index_fn)(int a, int b, const void *ctx);
void stable_sort_indices(int *idx, int n, cmp_index_fn cmp, const void *ctx);

/* minutiae.c */
int parse_xyt(const char *text, RawMinutia *out, int capacity);
int add_types_from_min(RawMinutia *rows, int n, const char *min_text);
int select_minutiae(const RawMinutia *in, int n, double min_quality, double dedup_radius, RawMinutia *out);

/* rch.c */
void minutia_moments(const double *x, const double *y, const double *theta, const double *q, int n,
                     double atom_radius, double (*out)[SCTC_DIM]);

/* template.c */
void build_template(const RawMinutia *records, int n, double source_dpi, Template *t);
void ghost_template(Template *t, const char *reason);
int template_valid(const Template *t);
int encode_template(const Template *t, unsigned char *buf, size_t cap, size_t *len);
int decode_template(const unsigned char *buf, size_t len, Template *t);

/* matcher.c */
void compare_templates(const Template *ref, const Template *probe, MatchResult *r);

/* lsap.c: minimum-cost assignment of a square matrix, as scipy.optimize.linear_sum_assignment */
int linear_sum_assignment(int n, const double *cost, int *col4row);

/* image.c: 8-bit grayscale from TIFF or BMP, with the resolution rule of sctc/cli.py */
int load_gray_image(const unsigned char *data, size_t len, unsigned char **pixels, int *width, int *height,
                    double *dpi, char *err, size_t errlen);

/* jpeg.c: baseline JPEG identical to Pillow/libjpeg-turbo save(quality=100, subsampling=0) for L images */
int encode_jpeg_q100(const unsigned char *pixels, int width, int height, unsigned char **out, size_t *outlen);

/* sha256.c */
void sha256(const unsigned char *data, size_t len, unsigned char digest[32]);

#endif
