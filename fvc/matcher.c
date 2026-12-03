/* One-to-one comparison, Eqs. (11)-(17): port of sctc/matching/matcher.py and assignment.py.
 * Licensed under the Apache License, Version 2.0. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "sctc_fvc.h"

#define DEG (SCTC_PI / 180.0)
/* MatcherParams */
#define CANDIDATE_COUNT 5
#define MIN_POSE_CANDIDATES 16
#define MAX_HYPOTHESES 8
#define EDGE_POSE_NEIGHBORS 8
#define EDGE_POSE_MIN_LENGTH 12.0
#define EDGE_POSE_MAX_LENGTH 120.0
#define EDGE_POSE_LENGTH_GATE 10.0
#define EDGE_POSE_ANGLE_GATE (25.0 * DEG)
#define EDGE_POSE_ORIENTATION_GATE (25.0 * DEG)
#define MAX_EDGE_POSE_PROPOSALS 192
#define POSE_TRANSLATION_SIGMA 18.0
#define POSE_ROTATION_SIGMA (15.0 * DEG)
#define HYPOTHESIS_TRANSLATION_NMS 10.0
#define HYPOTHESIS_ROTATION_NMS (10.0 * DEG)
#define POSITION_GATE 20.0
#define ORIENTATION_GATE (30.0 * DEG)
#define DESCRIPTOR_GATE 1.35
#define POSITION_COST_WEIGHT 0.45
#define ORIENTATION_COST_WEIGHT 0.25
#define DESCRIPTOR_COST_WEIGHT 0.3
#define QUALITY_COST_WEIGHT 0.1
#define TYPE_COST_WEIGHT 0.12
#define TYPE_MISMATCH_SIMILARITY 0.7
#define UNMATCHED_COST 0.92
#define REFINE_ITERATIONS 2
#define MIN_CORRESPONDENCES 4
#define NODE_SCORE_WEIGHT 0.65
#define EDGE_SCORE_WEIGHT 0.35
#define EDGE_DISTANCE_SIGMA 12.0
#define EDGE_ANGLE_SIGMA (20.0 * DEG)
#define BLOCKED 1000000.0

typedef struct { double rotation, tx, ty; } Pose;

static double *xmalloc(size_t count) { double *p = (double *)malloc(sizeof(double) * (count ? count : 1)); if (!p) abort(); return p; }
static int *imalloc(size_t count) { int *p = (int *)malloc(sizeof(int) * (count ? count : 1)); if (!p) abort(); return p; }

/* Eq. (11): Euclidean distance of the 48-D descriptors (pairwise sum over components). */
static void descriptor_distances(const Template *a, const Template *b, double *d)
{
    double sq[SCTC_DIM];
    int i, j, k;
    for (i = 0; i < a->n; i++)
        for (j = 0; j < b->n; j++) {
            double s;
            for (k = 0; k < SCTC_DIM; k++) { double diff = a->g[i][k] - b->g[j][k]; sq[k] = diff * diff; }
            s = pairwise_sum(sq, SCTC_DIM, 1);
            d[i * b->n + j] = sqrt(s > 0.0 ? s : 0.0);
        }
}

typedef struct { const double *d; int stride, fixed, by_row; } ColCtx;

static int cmp_row(int a, int b, const void *ctx)
{
    const ColCtx *c = (const ColCtx *)ctx;
    double x = c->by_row ? c->d[c->fixed * c->stride + a] : c->d[a * c->stride + c->fixed];
    double y = c->by_row ? c->d[c->fixed * c->stride + b] : c->d[b * c->stride + c->fixed];
    return x < y ? -1 : (x > y ? 1 : 0);
}

typedef struct { double d; int i, j; } Fallback;

static int cmp_fallback(const void *a, const void *b)
{
    const Fallback *x = (const Fallback *)a, *y = (const Fallback *)b;
    if (x->d != y->d) return x->d < y->d ? -1 : 1;
    if (x->i != y->i) return x->i < y->i ? -1 : 1;
    return x->j < y->j ? -1 : (x->j > y->j);
}

/* _mutual_candidates: mutual top-5 pairs; topped up from the 12 best-quality minutiae to 16 pairs. */
static int mutual_candidates(const Template *r, const Template *p, const double *d, int *ci, int *cj)
{
    int n = r->n, m = p->n, i, j, k, count = 0, ta = CANDIDATE_COUNT < m ? CANDIDATE_COUNT : m;
    int tb = CANDIDATE_COUNT < n ? CANDIDATE_COUNT : n;
    int *order, *btop, *rowo;
    ColCtx ctx;
    if (n == 0 || m == 0) return 0;
    btop = imalloc((size_t)tb * (size_t)m);
    order = imalloc((size_t)(n > m ? n : m));
    rowo = imalloc((size_t)n * (size_t)ta);
    ctx.d = d; ctx.stride = m;
    for (j = 0; j < m; j++) {             /* argsort along axis 0, first tb rows */
        for (i = 0; i < n; i++) order[i] = i;
        ctx.fixed = j; ctx.by_row = 0;
        stable_sort_indices(order, n, cmp_row, &ctx);
        for (k = 0; k < tb; k++) btop[k * m + j] = order[k];
    }
    for (i = 0; i < n; i++) {             /* argsort along axis 1, first ta columns */
        for (j = 0; j < m; j++) order[j] = j;
        ctx.fixed = i; ctx.by_row = 1;
        stable_sort_indices(order, m, cmp_row, &ctx);
        for (k = 0; k < ta; k++) rowo[i * ta + k] = order[k];
    }
    for (i = 0; i < n; i++)
        for (k = 0; k < ta; k++) {
            int jj = rowo[i * ta + k], hit = 0, b;
            for (b = 0; b < tb; b++) if (btop[b * m + jj] == i) { hit = 1; break; }
            if (hit) { ci[count] = i; cj[count] = jj; count++; }
        }
    if (count < MIN_POSE_CANDIDATES) {
        double *qr = xmalloc((size_t)n), *qp = xmalloc((size_t)m);
        int *qa = imalloc((size_t)n), *qb = imalloc((size_t)m), na, nb, a, b, f = 0;
        Fallback *fb;
        for (i = 0; i < n; i++) qr[i] = r->quality[i];
        for (j = 0; j < m; j++) qp[j] = p->quality[j];
        argsort_desc_reversed(qr, n, qa);
        argsort_desc_reversed(qp, m, qb);
        na = PREFERRED_MINUTIAE < n ? PREFERRED_MINUTIAE : n;
        nb = PREFERRED_MINUTIAE < m ? PREFERRED_MINUTIAE : m;
        fb = (Fallback *)malloc(sizeof(Fallback) * (size_t)(na * nb > 0 ? na * nb : 1));
        if (!fb) abort();
        for (a = 0; a < na; a++)
            for (b = 0; b < nb; b++) { fb[f].d = d[qa[a] * m + qb[b]]; fb[f].i = qa[a]; fb[f].j = qb[b]; f++; }
        qsort(fb, (size_t)f, sizeof(Fallback), cmp_fallback);   /* keys are unique (i, j) */
        for (k = 0; k < f; k++) {
            int exists = 0, e;
            for (e = 0; e < count; e++) if (ci[e] == fb[k].i && cj[e] == fb[k].j) { exists = 1; break; }
            if (!exists) { ci[count] = fb[k].i; cj[count] = fb[k].j; count++; }
            if (count >= MIN_POSE_CANDIDATES) break;
        }
        free(qr); free(qp); free(qa); free(qb); free(fb);
    }
    free(btop); free(order); free(rowo);
    return count;
}

typedef struct { int n; int *src, *tgt; double *len, *dir, *alpha, *beta; } Edges;

static void free_edges(Edges *e) { free(e->src); free(e->tgt); free(e->len); free(e->dir); free(e->alpha); free(e->beta); }

/* directed_edges: each minutia to its 8 nearest neighbours at 12-120 px. */
static void directed_edges(const Template *t, Edges *e)
{
    int n = t->n, s, j, k, cap = n * EDGE_POSE_NEIGHBORS;
    double *dist = xmalloc((size_t)n);
    int *order = imalloc((size_t)n);
    e->n = 0;
    e->src = imalloc((size_t)cap); e->tgt = imalloc((size_t)cap);
    e->len = xmalloc((size_t)cap); e->dir = xmalloc((size_t)cap); e->alpha = xmalloc((size_t)cap); e->beta = xmalloc((size_t)cap);
    for (s = 0; s < n; s++) {
        int taken = 0;
        for (j = 0; j < n; j++) {
            double dx = t->x[j] - t->x[s], dy = t->y[j] - t->y[s];
            dist[j] = sqrt(dx * dx + dy * dy);
        }
        stable_argsort(dist, n, order);
        for (k = 0; k < n && taken < EDGE_POSE_NEIGHBORS; k++) {
            int tg = order[k];
            double dx, dy, direction;
            if (tg == s || dist[tg] < EDGE_POSE_MIN_LENGTH || dist[tg] > EDGE_POSE_MAX_LENGTH) continue;
            dx = t->x[tg] - t->x[s]; dy = t->y[tg] - t->y[s];
            direction = atan2(dy, dx);
            e->src[e->n] = s; e->tgt[e->n] = tg; e->len[e->n] = dist[tg]; e->dir[e->n] = direction;
            e->alpha[e->n] = wrap_angle(direction - t->theta[s]);
            e->beta[e->n] = wrap_angle(t->theta[tg] - t->theta[s]);
            e->n++; taken++;
        }
    }
    free(dist); free(order);
}

/* edge_pose_proposals: compatible directed edge pairs propose rotations and midpoint translations. */
static int edge_pose_proposals(const Template *r, const Template *p, double *rot, double *tx, double *ty, double *w)
{
    Edges re, pe;
    int i, j, nc = 0, cap = 0, k, out;
    int *left = NULL, *right = NULL, *order;
    double *weights = NULL;
    directed_edges(r, &re);
    directed_edges(p, &pe);
    for (i = 0; i < re.n; i++)
        for (j = 0; j < pe.n; j++) {
            double ld = fabs(re.len[i] - pe.len[j]);
            double ad = fabs(wrap_angle(re.alpha[i] - pe.alpha[j]));
            double bd = fabs(wrap_angle(re.beta[i] - pe.beta[j]));
            if (ld <= EDGE_POSE_LENGTH_GATE && ad <= EDGE_POSE_ANGLE_GATE && bd <= EDGE_POSE_ORIENTATION_GATE) {
                double quality, u1 = ld / EDGE_POSE_LENGTH_GATE, u2 = ad / EDGE_POSE_ANGLE_GATE,
                       u3 = bd / EDGE_POSE_ORIENTATION_GATE;
                if (nc == cap) {
                    cap = cap ? 2 * cap : 1024;
                    left = (int *)realloc(left, sizeof(int) * (size_t)cap);
                    right = (int *)realloc(right, sizeof(int) * (size_t)cap);
                    weights = (double *)realloc(weights, sizeof(double) * (size_t)cap);
                    if (!left || !right || !weights) abort();
                }
                quality = sqrt(r->quality[re.src[i]] * r->quality[re.tgt[i]] * p->quality[pe.src[j]] * p->quality[pe.tgt[j]]);
                left[nc] = i; right[nc] = j;
                weights[nc] = quality * exp(-0.5 * (u1 * u1) - 0.5 * (u2 * u2) - 0.5 * (u3 * u3));
                nc++;
            }
        }
    order = imalloc((size_t)nc);
    argsort_desc_reversed(weights, nc, order);
    out = nc < MAX_EDGE_POSE_PROPOSALS ? nc : MAX_EDGE_POSE_PROPOSALS;
    for (k = 0; k < out; k++) {
        int o = order[k], a = left[o], b = right[o];
        double rotation = wrap_angle(re.dir[a] - pe.dir[b]);
        double rmx = 0.5 * (r->x[re.src[a]] + r->x[re.tgt[a]]), rmy = 0.5 * (r->y[re.src[a]] + r->y[re.tgt[a]]);
        double pmx = 0.5 * (p->x[pe.src[b]] + p->x[pe.tgt[b]]), pmy = 0.5 * (p->y[pe.src[b]] + p->y[pe.tgt[b]]);
        double c = cos(rotation), s = sin(rotation);
        rot[k] = rotation;
        tx[k] = rmx - (c * pmx - s * pmy);
        ty[k] = rmy - (s * pmx + c * pmy);
        w[k] = weights[o];
    }
    free(order); free(left); free(right); free(weights);
    free_edges(&re); free_edges(&pe);
    return out;
}

typedef struct { const double *score, *rot, *tx, *ty; } PoseCtx;

static int cmp_pose(int a, int b, const void *ctx)
{
    const PoseCtx *c = (const PoseCtx *)ctx;
    double ka = -c->score[a], kb = -c->score[b];
    if (ka != kb) return ka < kb ? -1 : 1;
    if (c->rot[a] != c->rot[b]) return c->rot[a] < c->rot[b] ? -1 : 1;
    if (c->tx[a] != c->tx[b]) return c->tx[a] < c->tx[b] ? -1 : 1;
    if (c->ty[a] != c->ty[b]) return c->ty[a] < c->ty[b] ? -1 : 1;
    return 0;
}

/* select_poses: kernel-density support, greedy non-maximum suppression, at most `limit` poses. */
static int select_poses(const double *rot, const double *tx, const double *ty, const double *w, int n, int limit,
                        Pose *poses)
{
    double *score = xmalloc((size_t)n);
    int *order = imalloc((size_t)n), *selected = imalloc((size_t)(limit > 0 ? limit : 1));
    int i, j, k, ns = 0;
    PoseCtx ctx;
    for (i = 0; i < n; i++) {
        double acc = 0.0;
        for (j = 0; j < n; j++) {
            double rd = wrap_angle(rot[i] - rot[j]) / POSE_ROTATION_SIGMA;
            double dx = tx[i] - tx[j], dy = ty[i] - ty[j];
            double td = sqrt(dx * dx + dy * dy) / POSE_TRANSLATION_SIGMA;
            acc += exp(-0.5 * (rd * rd) - 0.5 * (td * td)) * w[j];
        }
        score[i] = acc;
        order[i] = i;
    }
    ctx.score = score; ctx.rot = rot; ctx.tx = tx; ctx.ty = ty;
    stable_sort_indices(order, n, cmp_pose, &ctx);
    for (k = 0; k < n && ns < limit; k++) {
        int index = order[k], dup = 0, s;
        for (s = 0; s < ns && !dup; s++) {
            int p = selected[s];
            double dx = tx[index] - tx[p], dy = ty[index] - ty[p];
            if (fabs(wrap_angle(rot[index] - rot[p])) < HYPOTHESIS_ROTATION_NMS
                && sqrt(dx * dx + dy * dy) < HYPOTHESIS_TRANSLATION_NMS) dup = 1;
        }
        if (!dup) selected[ns++] = index;
    }
    for (k = 0; k < ns; k++) { poses[k].rotation = rot[selected[k]]; poses[k].tx = tx[selected[k]]; poses[k].ty = ty[selected[k]]; }
    free(score); free(order); free(selected);
    return ns;
}

/* pose_hypotheses: candidate-pair proposals followed by edge-pair proposals (Eq. 12). */
static int pose_hypotheses(const Template *r, const Template *p, const double *d, const int *ci, const int *cj, int nc,
                           Pose *poses)
{
    int cap = nc + MAX_EDGE_POSE_PROPOSALS, k, ne, total;
    double *rot = xmalloc((size_t)cap), *tx = xmalloc((size_t)cap), *ty = xmalloc((size_t)cap), *w = xmalloc((size_t)cap);
    for (k = 0; k < nc; k++) {
        int i = ci[k], j = cj[k];
        double rotation = wrap_angle(r->theta[i] - p->theta[j]);
        double c = cos(rotation), s = sin(rotation);
        double local = d[i * p->n + j] / DESCRIPTOR_GATE;
        rot[k] = rotation;
        tx[k] = r->x[i] - (p->x[j] * c + p->y[j] * (-s));
        ty[k] = r->y[i] - (p->x[j] * s + p->y[j] * c);
        w[k] = sqrt(r->quality[i] * p->quality[j]) * exp(-0.5 * (local * local));
    }
    ne = edge_pose_proposals(r, p, rot + nc, tx + nc, ty + nc, w + nc);
    total = select_poses(rot, tx, ty, w, nc + ne, MAX_HYPOTHESES, poses);
    free(rot); free(tx); free(ty); free(w);
    return total;
}

static void apply_point(const Pose *t, double x, double y, double *ox, double *oy)
{
    double c = cos(t->rotation), s = sin(t->rotation);
    *ox = (x * c + y * (-s)) + t->tx;
    *oy = (x * s + y * c) + t->ty;
}

/* Eq. (13) plus the partial assignment with unmatched cost 0.92 (assign_with_unmatched). */
static int assign(const Template *r, const Template *p, const Pose *t, const double *d, int pairs[][2])
{
    int n = r->n, m = p->n, size = n + m, i, j, np = 0;
    double *cost = xmalloc((size_t)n * (size_t)m), *aug = xmalloc((size_t)size * (size_t)size);
    int *col4row = imalloc((size_t)size);
    for (j = 0; j < m; j++) {
        double mx, my, turned = mod_2pi(p->theta[j] + t->rotation);
        apply_point(t, p->x[j], p->y[j], &mx, &my);
        for (i = 0; i < n; i++) {
            double dx = r->x[i] - mx, dy = r->y[i] - my;
            double position = sqrt(dx * dx + dy * dy);
            double orientation = fabs(wrap_angle(r->theta[i] - turned));
            double dd = d[i * m + j];
            double quality = sqrt(r->quality[i] * p->quality[j]);
            int mismatch = r->type[i] > 0 && p->type[j] > 0 && r->type[i] != p->type[j];
            double u1 = position / POSITION_GATE, u2 = orientation / ORIENTATION_GATE, u3 = dd / DESCRIPTOR_GATE;
            double c = POSITION_COST_WEIGHT * 0.5 * (u1 * u1) + ORIENTATION_COST_WEIGHT * 0.5 * (u2 * u2)
                       + DESCRIPTOR_COST_WEIGHT * 0.5 * (u3 * u3) + QUALITY_COST_WEIGHT * (1.0 - quality)
                       + TYPE_COST_WEIGHT * (mismatch ? 1.0 : 0.0);
            int feasible = position <= POSITION_GATE && orientation <= ORIENTATION_GATE && dd <= DESCRIPTOR_GATE;
            cost[i * m + j] = feasible ? c : BLOCKED;
        }
    }
    for (i = 0; i < size * size; i++) aug[i] = BLOCKED;      /* max(1e6, unmatched + 1000) */
    for (i = 0; i < n; i++) for (j = 0; j < m; j++) aug[i * size + j] = cost[i * m + j];
    for (i = n; i < size; i++) for (j = m; j < size; j++) aug[i * size + j] = 0.0;
    for (i = 0; i < n; i++) aug[i * size + m + i] = UNMATCHED_COST;
    for (j = 0; j < m; j++) aug[(n + j) * size + j] = UNMATCHED_COST;
    if (linear_sum_assignment(size, aug, col4row) == 0)
        for (i = 0; i < n; i++) {
            j = col4row[i];
            if (j >= 0 && j < m && cost[i * m + j] < UNMATCHED_COST) { pairs[np][0] = i; pairs[np][1] = j; np++; }
        }
    free(cost); free(aug); free(col4row);
    return np;
}

typedef struct { const double *v; } ValCtx;

static double weighted_median(const double *values, const double *weights, int n)
{
    int *order = imalloc((size_t)n), i, index;
    double *ws = xmalloc((size_t)n), cutoff, cum = 0.0, result;
    stable_argsort(values, n, order);
    for (i = 0; i < n; i++) ws[i] = weights[order[i]];
    cutoff = 0.5 * pairwise_sum(ws, (size_t)n, 1);
    index = n;
    for (i = 0; i < n; i++) { cum += ws[i]; if (cum >= cutoff) { index = i; break; } }
    result = values[order[index < n - 1 ? index : n - 1]];
    free(order); free(ws);
    return result;
}

/* refine_transform: robust weighted rigid fit (Eq. 14). */
static Pose refine_transform(const Template *r, const Template *p, int pairs[][2], int np, Pose current)
{
    double *w = xmalloc((size_t)np), *sw = xmalloc((size_t)np), *cw = xmalloc((size_t)np);
    double *ox = xmalloc((size_t)np), *oy = xmalloc((size_t)np);
    double total, cax, cay, cbx, cby, c00 = 0, c01 = 0, c10 = 0, c11 = 0, psi_p, psi_d, rotation, c, s;
    int k;
    Pose out;
    if (np < 2) { free(w); free(sw); free(cw); free(ox); free(oy); return current; }
    for (k = 0; k < np; k++) {
        int i = pairs[k][0], j = pairs[k][1];
        double mx, my, dx, dy, residual, wk;
        apply_point(&current, p->x[j], p->y[j], &mx, &my);
        dx = r->x[i] - mx; dy = r->y[i] - my;
        residual = sqrt(dx * dx + dy * dy);
        wk = sqrt(r->quality[i] * p->quality[j]);
        wk = wk * fmin(1.0, POSITION_GATE / fmax(residual, 1e-9));
        w[k] = fmax(wk, 1e-6);
    }
    total = pairwise_sum(w, (size_t)np, 1);
    for (k = 0; k < np; k++) w[k] /= total;
    cax = r->x[pairs[0][0]] * w[0]; cay = r->y[pairs[0][0]] * w[0];
    cbx = p->x[pairs[0][1]] * w[0]; cby = p->y[pairs[0][1]] * w[0];
    for (k = 1; k < np; k++) {
        cax += r->x[pairs[k][0]] * w[k]; cay += r->y[pairs[k][0]] * w[k];
        cbx += p->x[pairs[k][1]] * w[k]; cby += p->y[pairs[k][1]] * w[k];
    }
    for (k = 0; k < np; k++) {
        double ax = (r->x[pairs[k][0]] - cax) * w[k], ay = (r->y[pairs[k][0]] - cay) * w[k];
        double bx = p->x[pairs[k][1]] - cbx, by = p->y[pairs[k][1]] - cby;
        c00 += bx * ax; c01 += bx * ay; c10 += by * ax; c11 += by * ay;
    }
    /* optimal proper rotation of the weighted Procrustes problem (equal to the SVD solution) */
    psi_p = atan2(c01 - c10, c00 + c11);
    for (k = 0; k < np; k++) {
        double delta = wrap_angle(r->theta[pairs[k][0]] - p->theta[pairs[k][1]]);
        sw[k] = w[k] * sin(delta);
        cw[k] = w[k] * cos(delta);
    }
    psi_d = atan2(pairwise_sum(sw, (size_t)np, 1), pairwise_sum(cw, (size_t)np, 1));
    rotation = atan2(0.7 * sin(psi_p) + 0.3 * sin(psi_d), 0.7 * cos(psi_p) + 0.3 * cos(psi_d));
    c = cos(rotation); s = sin(rotation);
    for (k = 0; k < np; k++) {
        double bx = p->x[pairs[k][1]], by = p->y[pairs[k][1]];
        ox[k] = r->x[pairs[k][0]] - ((bx * c + by * (-s)) + 0.0);
        oy[k] = r->y[pairs[k][0]] - ((bx * s + by * c) + 0.0);
    }
    out.rotation = rotation;
    out.tx = weighted_median(ox, w, np);
    out.ty = weighted_median(oy, w, np);
    free(w); free(sw); free(cw); free(ox); free(oy);
    return out;
}

/* Eq. (16), edge term. */
static double edge_score(const Template *r, const Template *p, int pairs[][2], int np)
{
    int u, v, count = 0, total_pairs = np * (np - 1) / 2;
    double *values, *weights, total, dot = 0.0;
    if (np < 2) return 0.0;
    values = xmalloc((size_t)total_pairs); weights = xmalloc((size_t)total_pairs);
    for (u = 0; u < np; u++)
        for (v = u + 1; v < np; v++) {
            int ia = pairs[u][0], ib = pairs[u][1], ja = pairs[v][0], jb = pairs[v][1];
            double eax = r->x[ja] - r->x[ia], eay = r->y[ja] - r->y[ia];
            double ebx = p->x[jb] - p->x[ib], eby = p->y[jb] - p->y[ib];
            double dd = fabs(sqrt(eax * eax + eay * eay) - sqrt(ebx * ebx + eby * eby)) / EDGE_DISTANCE_SIGMA;
            double aa = atan2(eay, eax) - r->theta[ia], ab = atan2(eby, ebx) - p->theta[ib];
            double ad = fabs(wrap_angle(aa - ab)) / EDGE_ANGLE_SIGMA;
            values[count] = exp(-0.5 * (dd * dd) - 0.5 * (ad * ad));
            weights[count] = sqrt(r->quality[ia] * r->quality[ja] * p->quality[ib] * p->quality[jb]);
            count++;
        }
    total = pairwise_sum(weights, (size_t)count, 1);
    for (u = 0; u < count; u++) dot += values[u] * weights[u];
    free(values); free(weights);
    return total <= 1e-12 ? 0.0 : dot / total;
}

/* Eq. (16): node term, edge term and score of one refined hypothesis. */
static double score_hypothesis(const Template *r, const Template *p, const Pose *t, int pairs[][2], int np,
                               const double *d, double *node_out, double *edge_out)
{
    double *terms, rq[SCTC_MAX_MINUTIAE], pq[SCTC_MAX_MINUTIAE], rt, pt, denominator, node, edge, coverage, score;
    int k;
    *node_out = 0.0; *edge_out = 0.0;
    if (np < MIN_CORRESPONDENCES) return 0.0;
    terms = xmalloc((size_t)np);
    for (k = 0; k < np; k++) {
        int i = pairs[k][0], j = pairs[k][1];
        double mx, my, dx, dy, position, orientation, quality, ts, u1, u2, u3;
        int known = r->type[i] > 0 && p->type[j] > 0, same = r->type[i] == p->type[j];
        apply_point(t, p->x[j], p->y[j], &mx, &my);
        dx = r->x[i] - mx; dy = r->y[i] - my;
        position = sqrt(dx * dx + dy * dy);
        orientation = fabs(wrap_angle(r->theta[i] - mod_2pi(p->theta[j] + t->rotation)));
        quality = sqrt(r->quality[i] * p->quality[j]);
        ts = (known && !same) ? TYPE_MISMATCH_SIMILARITY : 1.0;
        u1 = position / POSITION_GATE; u2 = orientation / ORIENTATION_GATE; u3 = d[i * p->n + j] / DESCRIPTOR_GATE;
        terms[k] = quality * ts * exp(-0.5 * (u1 * u1) - 0.5 * (u2 * u2) - 0.5 * (u3 * u3));
    }
    for (k = 0; k < r->n; k++) rq[k] = r->quality[k];
    for (k = 0; k < p->n; k++) pq[k] = p->quality[k];
    rt = pairwise_sum(rq, (size_t)r->n, 1);
    pt = pairwise_sum(pq, (size_t)p->n, 1);
    denominator = sqrt(fmax(rt, 1e-12) * fmax(pt, 1e-12));
    node = pairwise_sum(terms, (size_t)np, 1) / denominator;
    edge = edge_score(r, p, pairs, np);
    coverage = fmin(1.0, (double)np / (double)MIN_CORRESPONDENCES);
    score = coverage * (NODE_SCORE_WEIGHT * node + EDGE_SCORE_WEIGHT * edge);
    free(terms);
    *node_out = node; *edge_out = edge;
    return score < 0.0 ? 0.0 : (score > 1.0 ? 1.0 : score);
}

/* compare: best refined hypothesis by (score, |C|, node, edge); score 0 for ghost templates. */
void compare_templates(const Template *r, const Template *p, MatchResult *res)
{
    double *d;
    int *ci, *cj, nc, nposes, h, have = 0;
    Pose poses[MAX_HYPOTHESES];
    static int pairs[SCTC_MAX_MINUTIAE][2];
    memset(res, 0, sizeof(*res));
    if (!template_valid(r) || !template_valid(p)) return;
    d = xmalloc((size_t)r->n * (size_t)p->n);
    descriptor_distances(r, p, d);
    ci = imalloc((size_t)r->n * CANDIDATE_COUNT + MIN_POSE_CANDIDATES);
    cj = imalloc((size_t)r->n * CANDIDATE_COUNT + MIN_POSE_CANDIDATES);
    nc = mutual_candidates(r, p, d, ci, cj);
    nposes = pose_hypotheses(r, p, d, ci, cj, nc, poses);
    for (h = 0; h < nposes; h++) {
        Pose t = poses[h];
        int np = 0, it, k;
        double score, node, edge;
        for (it = 0; it < REFINE_ITERATIONS + 1; it++) {
            np = assign(r, p, &t, d, pairs);
            if (np < 2) break;
            t = refine_transform(r, p, pairs, np, t);
        }
        score = score_hypothesis(r, p, &t, pairs, np, d, &node, &edge);
        if (!have || score > res->score || (score == res->score && (np > res->npairs || (np == res->npairs
            && (node > res->node || (node == res->node && edge > res->edge)))))) {
            have = 1;
            res->score = score; res->node = node; res->edge = edge; res->npairs = np;
            res->rotation = t.rotation; res->tx = t.tx; res->ty = t.ty;
            for (k = 0; k < np; k++) { res->pairs[k][0] = pairs[k][0]; res->pairs[k][1] = pairs[k][1]; }
        }
    }
    if (res->score < 0.0) res->score = 0.0;
    free(d); free(ci); free(cj);
}
