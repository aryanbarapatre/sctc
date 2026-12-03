/* Numeric helpers with NumPy semantics.  Licensed under the Apache License, Version 2.0. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "sctc_fvc.h"

/* numpy.remainder for float64: the result has the sign of the divisor. */
double py_mod(double a, double b)
{
    double m = fmod(a, b);
    if (m != 0.0) {
        if ((b < 0.0) != (m < 0.0)) m += b;
    } else {
        m = copysign(0.0, b);
    }
    return m;
}

/* sctc.types.wrap_angle: (a + pi) % (2 pi) - pi, in [-pi, pi). */
double wrap_angle(double a) { return py_mod(a + SCTC_PI, 2.0 * SCTC_PI) - SCTC_PI; }

/* numpy.mod(a, 2 pi). */
double mod_2pi(double a) { return py_mod(a, 2.0 * SCTC_PI); }

/* NumPy's pairwise summation (pairwise_sum_DOUBLE), used by np.sum along a contiguous axis. */
double pairwise_sum(const double *a, size_t n, size_t stride)
{
    if (n < 8) {
        double res = 0.0;
        size_t i;
        for (i = 0; i < n; i++) res += a[i * stride];
        return res;
    } else if (n <= 128) {
        double r[8], res;
        size_t i, j;
        for (j = 0; j < 8; j++) r[j] = a[j * stride];
        for (i = 8; i < n - (n % 8); i += 8)
            for (j = 0; j < 8; j++) r[j] += a[(i + j) * stride];
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    } else {
        size_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2, stride) + pairwise_sum(a + n2 * stride, n - n2, stride);
    }
}

/* Stable merge sort of an index array with a comparator (ties keep the input order). */
static void merge_sort(int *idx, int *tmp, int n, cmp_index_fn cmp, const void *ctx)
{
    int mid, i, j, k;
    if (n < 2) return;
    mid = n / 2;
    merge_sort(idx, tmp, mid, cmp, ctx);
    merge_sort(idx + mid, tmp, n - mid, cmp, ctx);
    i = 0; j = mid; k = 0;
    while (i < mid && j < n) {
        if (cmp(idx[j], idx[i], ctx) < 0) tmp[k++] = idx[j++];
        else tmp[k++] = idx[i++];
    }
    while (i < mid) tmp[k++] = idx[i++];
    while (j < n) tmp[k++] = idx[j++];
    memcpy(idx, tmp, sizeof(int) * (size_t)n);
}

void stable_sort_indices(int *idx, int n, cmp_index_fn cmp, const void *ctx)
{
    int *tmp;
    if (n < 2) return;
    tmp = (int *)malloc(sizeof(int) * (size_t)n);
    if (!tmp) abort();
    merge_sort(idx, tmp, n, cmp, ctx);
    free(tmp);
}

static int cmp_key(int a, int b, const void *ctx)
{
    const double *k = (const double *)ctx;
    if (k[a] < k[b]) return -1;
    if (k[a] > k[b]) return 1;
    return 0;
}

/* numpy.argsort(keys, kind="mergesort"): ascending, ties in index order. */
void stable_argsort(const double *keys, int n, int *order)
{
    int i;
    for (i = 0; i < n; i++) order[i] = i;
    stable_sort_indices(order, n, cmp_key, keys);
}

/* numpy.argsort(keys, kind="mergesort")[::-1]: descending, ties in reverse index order. */
void argsort_desc_reversed(const double *keys, int n, int *order)
{
    int i, t;
    stable_argsort(keys, n, order);
    for (i = 0; i < n / 2; i++) {
        t = order[i];
        order[i] = order[n - 1 - i];
        order[n - 1 - i] = t;
    }
}
