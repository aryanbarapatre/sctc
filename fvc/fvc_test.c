/* Test harness for the parity checks (not part of an FVC submission).
 *   fvc_test jpeg <image> <out.jpg>          JPEG handed to MINDTCT
 *   fvc_test enroll <image> <template>        template without an output record
 *   fvc_test match-batch <list> <out>         list lines "left<TAB>right"; full-precision results
 * Licensed under the Apache License, Version 2.0. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform_win.h"

static int cmd_jpeg(wchar_t **argv)
{
    unsigned char *file, *pix, *jpg;
    size_t len, jlen;
    int w, h;
    double dpi;
    char err[200];
    if (sctc_read_file(argv[2], &file, &len, 64u << 20) != 0) return 1;
    if (load_gray_image(file, len, &pix, &w, &h, &dpi, err, sizeof(err)) != 0) { fprintf(stderr, "%s\n", err); return 1; }
    if (encode_jpeg_q100(pix, w, h, &jpg, &jlen) != 0) return 1;
    printf("%d %d %.17g\n", w, h, dpi);
    return sctc_atomic_write(argv[3], jpg, jlen) == 0 ? 0 : 1;
}

static int cmd_enroll(wchar_t **argv)
{
    static Template t;
    static unsigned char buf[MAX_TEMPLATE_BYTES];
    size_t len;
    char err[200];
    if (sctc_enroll_image(argv[2], argv[3], &t, err, sizeof(err)) != 0) { fprintf(stderr, "%s\n", err); return 1; }
    if (encode_template(&t, buf, sizeof(buf), &len) != 0) return 1;
    return sctc_atomic_write(argv[3], buf, len) == 0 ? 0 : 1;
}

static int load(const char *path, Template *t)
{
    FILE *f = fopen(path, "rb");
    static unsigned char buf[MAX_TEMPLATE_BYTES + 1];
    size_t n;
    if (!f) return -1;
    n = fread(buf, 1, sizeof(buf), f);
    fclose(f);
    return decode_template(buf, n, t);
}

static int cmd_match_batch(const char *list, const char *outpath)
{
    FILE *in = fopen(list, "r"), *out = fopen(outpath, "w");
    char line[4096];
    static Template a, b;
    static MatchResult r;
    if (!in || !out) return 1;
    while (fgets(line, sizeof(line), in)) {
        char *tab = strchr(line, '\t'), *nl;
        int k;
        if (!tab) continue;
        *tab = '\0';
        nl = strpbrk(tab + 1, "\r\n");
        if (nl) *nl = '\0';
        if (load(line, &a) != 0 || load(tab + 1, &b) != 0) { fprintf(out, "%s\t%s\tERROR\n", line, tab + 1); continue; }
        compare_templates(&a, &b, &r);
        fprintf(out, "%s\t%s\t%.17g\t%.17g\t%.17g\t%d\t", line, tab + 1, r.score, r.node, r.edge, r.npairs);
        for (k = 0; k < r.npairs; k++) fprintf(out, "%s%d:%d", k ? "," : "", r.pairs[k][0], r.pairs[k][1]);
        fprintf(out, "\n");
    }
    fclose(in); fclose(out);
    return 0;
}

int main(int argc_unused, char **argv8)
{
    int argc;
    wchar_t **argv = sctc_args(&argc);
    (void)argc_unused;
    if (argc == 4 && wcscmp(argv[1], L"jpeg") == 0) return cmd_jpeg(argv);
    if (argc == 4 && wcscmp(argv[1], L"enroll") == 0) return cmd_enroll(argv);
    if (argc == 4 && wcscmp(argv[1], L"match-batch") == 0) return cmd_match_batch(argv8[2], argv8[3]);
    fprintf(stderr, "usage: fvc_test jpeg|enroll|match-batch ...\n");
    return 2;
}
