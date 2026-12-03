/* enroll.exe <imagefile> <templatefile> <outputfile>
 *
 * FVC-onGoing fingerprint-verification enrollment: one image -> one
 * self-contained SCTC verification template.  Appends
 * "imagefile templatefile OK|FAIL" to outputfile.  A failed enrollment writes
 * a ghost template (zero minutiae), so every comparison involving it scores 0.
 * The program reads only its arguments and the bundled mindtct.exe (verified
 * by SHA-256) and keeps no state between calls.
 * Licensed under the Apache License, Version 2.0. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform_win.h"

int main(void)
{
    int argc, ok = 1;
    wchar_t **argv = sctc_args(&argc);
    static Template t;
    static unsigned char buf[MAX_TEMPLATE_BYTES];
    char err[200], *image, *tpl, *line;
    size_t len, need;
    if (!argv || argc != 4) {
        printf("\nSyntax error.\nUse: enroll <imagefile> <templatefile> <outputfile>\n");
        return 2;
    }
    err[0] = '\0';
    if (sctc_enroll_image(argv[1], argv[2], &t, err, sizeof(err)) != 0) {
        char reason[256];
        snprintf(reason, sizeof(reason), "enrollment_failed:%s", err);
        ghost_template(&t, reason);
        ok = 0;
    } else if (!template_valid(&t)) {
        char reason[256];
        snprintf(reason, sizeof(reason), "%s", t.failure[0] ? t.failure : "invalid");
        ghost_template(&t, reason);
        ok = 0;
    }
    if (encode_template(&t, buf, sizeof(buf), &len) != 0 || sctc_atomic_write(argv[2], buf, len) != 0) ok = 0;
    image = sctc_utf8(argv[1]);
    tpl = sctc_utf8(argv[2]);
    need = strlen(image) + strlen(tpl) + 64;
    line = (char *)malloc(need);
    if (!line) return 1;
    snprintf(line, need, "%15s %15s %4s\r\n", image, tpl, ok ? "OK" : "FAIL");
    if (sctc_append_record(argv[3], line) != 0) ok = 0;
    free(line); free(image); free(tpl);
    sctc_free_args(argv);
    return ok ? 0 : 1;
}
