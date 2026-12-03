/* match.exe <templatefile1> <templatefile2> <outputfile>
 *
 * FVC-onGoing fingerprint-verification matching: appends
 * "templatefile1 templatefile2 OK|FAIL similarity" to outputfile, with the
 * SCTC matcher score s in [0, 1] (Eq. 16 of the SCTC paper); the first
 * template is the reference.  Any comparison with a ghost template scores 0.
 * Stateless: reads only its arguments.
 * Licensed under the Apache License, Version 2.0. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform_win.h"

int main(void)
{
    int argc, ok = 1;
    wchar_t **argv = sctc_args(&argc);
    static Template a, b;
    static MatchResult r;
    unsigned char *da = NULL, *db = NULL;
    size_t la, lb, need;
    double score = 0.0;
    char *left, *right, *line;
    if (!argv || argc != 4) {
        printf("\nSyntax error.\nUse: match <templatefile1> <templatefile2> <outputfile>\n");
        return 2;
    }
    if (sctc_read_file(argv[1], &da, &la, MAX_TEMPLATE_BYTES) != 0 || sctc_read_file(argv[2], &db, &lb, MAX_TEMPLATE_BYTES) != 0
        || decode_template(da, la, &a) != 0 || decode_template(db, lb, &b) != 0) {
        ok = 0;
    } else {
        compare_templates(&a, &b, &r);
        score = r.score;
        if (!isfinite(score) || score < 0.0 || score > 1.0) { ok = 0; score = 0.0; }
    }
    free(da); free(db);
    left = sctc_utf8(argv[1]);
    right = sctc_utf8(argv[2]);
    need = strlen(left) + strlen(right) + 64;
    line = (char *)malloc(need);
    if (!line) return 1;
    snprintf(line, need, "%15s %15s %4s %8.6f\r\n", left, right, ok ? "OK" : "FAIL", ok ? score : 0.0);
    if (sctc_append_record(argv[3], line) != 0) ok = 0;
    free(line); free(left); free(right);
    sctc_free_args(argv);
    return ok ? 0 : 1;
}
