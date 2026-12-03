/* Windows layer of the SCTC FVC programs.  Licensed under the Apache License, Version 2.0. */
#ifndef SCTC_PLATFORM_WIN_H
#define SCTC_PLATFORM_WIN_H

#include <wchar.h>

#include "sctc_fvc.h"

wchar_t **sctc_args(int *argc);
void sctc_free_args(wchar_t **argv);
char *sctc_utf8(const wchar_t *w);
int sctc_read_file(const wchar_t *path, unsigned char **data, size_t *len, size_t limit);
int sctc_atomic_write(const wchar_t *path, const unsigned char *data, size_t len);
int sctc_append_record(const wchar_t *path, const char *line);
int sctc_enroll_image(const wchar_t *image, const wchar_t *template_path, Template *t, char *err, size_t errlen);

#endif
