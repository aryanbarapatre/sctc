/* Minimum-cost assignment of a square cost matrix by shortest augmenting paths (Crouse's variant of the
 * Jonker-Volgenant algorithm), following the order of operations of SciPy's linear_sum_assignment
 * (scipy/optimize/rectangular_lsap) so that ties resolve the same way.
 * Licensed under the Apache License, Version 2.0. */
#include <math.h>
#include <stdlib.h>

#include "sctc_fvc.h"

static int augmenting_path(int nc, const double *cost, double *u, double *v, int *path, int *row4col,
                           double *spc, int i, char *SR, char *SC, int *remaining, double *p_min)
{
    double minVal = 0.0;
    int num_remaining = nc, it, sink = -1, k;
    for (it = 0; it < nc; it++) remaining[it] = nc - it - 1;
    for (k = 0; k < nc; k++) { SR[k] = 0; SC[k] = 0; spc[k] = INFINITY; }
    while (sink == -1) {
        int index = -1, j;
        double lowest = INFINITY;
        SR[i] = 1;
        for (it = 0; it < num_remaining; it++) {
            double r;
            j = remaining[it];
            r = minVal + cost[(size_t)i * (size_t)nc + (size_t)j] - u[i] - v[j];
            if (r < spc[j]) { path[j] = i; spc[j] = r; }
            if (spc[j] < lowest || (spc[j] == lowest && row4col[j] == -1)) { lowest = spc[j]; index = it; }
        }
        minVal = lowest;
        if (minVal == INFINITY) return -1;
        j = remaining[index];
        if (row4col[j] == -1) sink = j;
        else i = row4col[j];
        SC[j] = 1;
        remaining[index] = remaining[--num_remaining];
    }
    *p_min = minVal;
    return sink;
}

int linear_sum_assignment(int n, const double *cost, int *col4row)
{
    double *u, *v, *spc;
    int *path, *row4col, *remaining, cur, i, j, status = 0;
    char *SR, *SC;
    if (n <= 0) return 0;
    u = (double *)calloc((size_t)n, sizeof(double));
    v = (double *)calloc((size_t)n, sizeof(double));
    spc = (double *)malloc(sizeof(double) * (size_t)n);
    path = (int *)malloc(sizeof(int) * (size_t)n);
    row4col = (int *)malloc(sizeof(int) * (size_t)n);
    remaining = (int *)malloc(sizeof(int) * (size_t)n);
    SR = (char *)malloc((size_t)n);
    SC = (char *)malloc((size_t)n);
    if (!u || !v || !spc || !path || !row4col || !remaining || !SR || !SC) abort();
    for (i = 0; i < n; i++) { path[i] = -1; row4col[i] = -1; col4row[i] = -1; }
    for (cur = 0; cur < n; cur++) {
        double minVal;
        int sink = augmenting_path(n, cost, u, v, path, row4col, spc, cur, SR, SC, remaining, &minVal);
        if (sink < 0) { status = -1; break; }
        u[cur] += minVal;
        for (i = 0; i < n; i++)
            if (SR[i] && i != cur) u[i] += minVal - spc[col4row[i]];
        for (j = 0; j < n; j++)
            if (SC[j]) v[j] -= minVal - spc[j];
        j = sink;
        for (;;) {
            int r = path[j], tmp;
            row4col[j] = r;
            tmp = col4row[r]; col4row[r] = j; j = tmp;
            if (r == cur) break;
        }
    }
    free(u); free(v); free(spc); free(path); free(row4col); free(remaining); free(SR); free(SC);
    return status;
}
