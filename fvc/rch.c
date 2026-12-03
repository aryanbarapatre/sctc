/* Rank-conditioned harmonic (RCH) descriptor, Eqs. (1)-(8): port of sctc/descriptor/rch.py.
 * Licensed under the Apache License, Version 2.0. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "sctc_fvc.h"

static const double RADIAL_CENTERS[4] = {0.125, 0.375, 0.625, 0.875};
#define NSTATES 5
#define NCHANNELS 24

/* atoms(s): (0,0), (s,0), (-s,0), (0,s), (0,-s); one atom at the origin when s = 0. */
static int atoms(double s, double st[NSTATES][2])
{
    static const double unit[NSTATES][2] = {{0.0, 0.0}, {1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}};
    int k;
    if (s == 0.0) { st[0][0] = 0.0; st[0][1] = 0.0; return 1; }
    for (k = 0; k < NSTATES; k++) { st[k][0] = s * unit[k][0]; st[k][1] = s * unit[k][1]; }
    return NSTATES;
}

/* Eq. (3) for one (distance, alpha, beta, weight): 24 complex channels in (c, m, n) order. */
static void channels(double distance, double alpha, double beta, double weight, double re[NCHANNELS],
                     double im[NCHANNELS])
{
    int c, m, n, ch = 0;
    for (c = 0; c < 4; c++) {
        double u = (distance / NEIGHBORHOOD_RADIUS - RADIAL_CENTERS[c]) / RADIAL_SIGMA;
        double radial = exp(-0.5 * (u * u));
        double wr = weight * radial;
        for (m = 0; m <= 2; m++) {
            for (n = 0; n <= 1; n++) {
                double phase = (double)m * alpha + (double)n * beta;
                re[ch] = wr * cos(phase);
                im[ch] = wr * sin(phase);
                ch++;
            }
        }
    }
}

/* minutia_moments: unit-normalised 48-D RCH rows for every minutia as anchor (Eq. 5). */
void minutia_moments(const double *px, const double *py, const double *theta, const double *q, int count,
                     double atom_radius, double (*out)[SCTC_DIM])
{
    double st[NSTATES][2], disp[NSTATES][NSTATES][2];
    double reach, maxnorm = 0.0, prob;
    int na, a, t, i;
    int *idx = (int *)malloc(sizeof(int) * (size_t)(count > 0 ? count : 1));
    double *dist = NULL, *alpha = NULL;
    if (!idx) abort();
    na = atoms(atom_radius, st);
    for (a = 0; a < na; a++) {
        double nrm = sqrt(st[a][0] * st[a][0] + st[a][1] * st[a][1]);
        if (nrm > maxnorm) maxnorm = nrm;
    }
    reach = NEIGHBORHOOD_RADIUS + 2.0 * maxnorm;
    prob = 1.0 / (double)na;
    /* displacement[a][t] = state t - state a (the relative displacement D_j - A, Eq. 2) */
    for (a = 0; a < na; a++)
        for (t = 0; t < na; t++) {
            disp[a][t][0] = st[t][0] - st[a][0];
            disp[a][t][1] = st[t][1] - st[a][1];
        }
    for (i = 0; i < count; i++) {
        int nn = 0, j, other, k, kk;
        double c = cos(theta[i]), s = sin(theta[i]);
        double joint_re[NCHANNELS], joint_im[NCHANNELS], row[SCTC_DIM], sq[SCTC_DIM], norm;
        double state_weight = prob * prob;
        for (j = 0; j < count; j++) {
            double dx = px[j] - px[i], dy = py[j] - py[i];
            if (j != i && sqrt(dx * dx + dy * dy) <= reach) idx[nn++] = j;
        }
        memset(out[i], 0, sizeof(double) * SCTC_DIM);
        if (nn == 0) continue;
        dist = (double *)realloc(dist, sizeof(double) * (size_t)(na * nn * na));
        alpha = (double *)realloc(alpha, sizeof(double) * (size_t)(na * nn * na));
        if (!dist || !alpha) abort();
        /* distance[a][j][t] and alpha[a][j][t] (Eq. 2), computed as in minutia_moments */
        for (a = 0; a < na; a++)
            for (j = 0; j < nn; j++) {
                double dx = px[idx[j]] - px[i], dy = py[idx[j]] - py[i];
                double lx = dx * c + dy * s, ly = dx * (-s) + dy * c;
                for (t = 0; t < na; t++) {
                    double ddx = disp[a][t][0], ddy = disp[a][t][1];
                    double ex = dx + (ddx * c + ddy * (-s)), ey = dy + (ddx * s + ddy * c);
                    double zx = lx + ddx, zy = ly + ddy;
                    dist[(a * nn + j) * na + t] = sqrt(ex * ex + ey * ey);
                    alpha[(a * nn + j) * na + t] = atan2(zy, zx);
                }
            }
        kk = NEIGHBORHOOD_K < nn ? NEIGHBORHOOD_K : nn;
        for (k = 0; k < NCHANNELS; k++) { joint_re[k] = 0.0; joint_im[k] = 0.0; }
        /* rank_feature_expectation: exact inclusion probability of every active (anchor state, target,
         * target state) by the conditional Poisson-binomial recursion (Eqs. 6-8, Theorem 1) */
        for (j = 0; j < nn; j++) {
            double beta = wrap_angle(theta[idx[j]] - theta[i]);
            double weight = sqrt(q[i] * q[idx[j]]);
            double acc_re[NCHANNELS], acc_im[NCHANNELS];
            for (k = 0; k < NCHANNELS; k++) { acc_re[k] = 0.0; acc_im[k] = 0.0; }
            for (a = 0; a < na; a++)
                for (t = 0; t < na; t++) {
                    double target = dist[(a * nn + j) * na + t];
                    double coef[NEIGHBORHOOD_K], old[NEIGHBORHOOD_K], inclusion, w;
                    double re[NCHANNELS], im[NCHANNELS];
                    if (!(target <= NEIGHBORHOOD_RADIUS)) continue;
                    coef[0] = 1.0;
                    for (k = 1; k < kk; k++) coef[k] = 0.0;
                    for (other = 0; other < nn; other++) {
                        double p = 0.0;
                        int tt;
                        for (tt = 0; tt < na; tt++) {
                            double comp = dist[(a * nn + other) * na + tt];
                            if (comp < target || (comp == target && other < j)) p += prob;
                        }
                        if (other == j) p = 0.0;
                        memcpy(old, coef, sizeof(double) * (size_t)kk);
                        for (k = 0; k < kk; k++) coef[k] *= 1.0 - p;
                        for (k = 1; k < kk; k++) coef[k] += old[k - 1] * p;
                    }
                    inclusion = pairwise_sum(coef, (size_t)kk, 1);
                    w = state_weight * inclusion;
                    channels(target, alpha[(a * nn + j) * na + t], beta, weight, re, im);
                    for (k = 0; k < NCHANNELS; k++) { acc_re[k] += w * re[k]; acc_im[k] += w * im[k]; }
                }
            for (k = 0; k < NCHANNELS; k++) { joint_re[k] += acc_re[k]; joint_im[k] += acc_im[k]; }
        }
        for (k = 0; k < NCHANNELS; k++) { row[2 * k] = joint_re[k]; row[2 * k + 1] = joint_im[k]; }
        for (k = 0; k < SCTC_DIM; k++) sq[k] = row[k] * row[k];
        norm = sqrt(pairwise_sum(sq, SCTC_DIM, 1));
        if (norm > 1e-12)
            for (k = 0; k < SCTC_DIM; k++) out[i][k] = row[k] / norm;
    }
    free(idx); free(dist); free(alpha);
}
