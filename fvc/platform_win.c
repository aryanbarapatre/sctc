/* Windows layer: arguments, files, the bundled MINDTCT process and the enrollment pipeline
 * (port of sctc/cli.py enroll_main / match_main and sctc.minutiae.extract_minutiae).
 * Licensed under the Apache License, Version 2.0. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform_win.h"

/* SHA-256 of the NIST NBIS MINDTCT binary used for every SCTC result (sctc/identity.py). */
static const char MINDTCT_SHA256[] = "3fb6447c46ebace2bfd741f643fa24b616ba7bb2bc436244b97543ed05d56213";
#define MINDTCT_TIMEOUT_MS 4000

wchar_t **sctc_args(int *argc) { return CommandLineToArgvW(GetCommandLineW(), argc); }

void sctc_free_args(wchar_t **argv) { if (argv) LocalFree(argv); }

char *sctc_utf8(const wchar_t *w)
{
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    char *s = (char *)malloc(n > 0 ? (size_t)n : 1);
    if (!s) abort();
    if (n <= 0) { s[0] = '\0'; return s; }
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s, n, NULL, NULL);
    return s;
}

int sctc_read_file(const wchar_t *path, unsigned char **data, size_t *len, size_t limit)
{
    HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    LARGE_INTEGER size;
    DWORD got;
    unsigned char *buf;
    if (h == INVALID_HANDLE_VALUE) return -1;
    if (!GetFileSizeEx(h, &size) || size.QuadPart < 0 || (uint64_t)size.QuadPart > limit) { CloseHandle(h); return -1; }
    buf = (unsigned char *)malloc(size.QuadPart > 0 ? (size_t)size.QuadPart : 1);
    if (!buf) abort();
    if (size.QuadPart > 0 && (!ReadFile(h, buf, (DWORD)size.QuadPart, &got, NULL) || got != (DWORD)size.QuadPart)) {
        free(buf); CloseHandle(h); return -1;
    }
    CloseHandle(h);
    *data = buf; *len = (size_t)size.QuadPart;
    return 0;
}

static int write_all(HANDLE h, const unsigned char *data, size_t len)
{
    while (len > 0) {
        DWORD put = 0, chunk = len > 0x40000000u ? 0x40000000u : (DWORD)len;
        if (!WriteFile(h, data, chunk, &put, NULL) || put == 0) return -1;
        data += put; len -= put;
    }
    return 0;
}

static wchar_t *directory_of(const wchar_t *path)
{
    size_t n = wcslen(path);
    wchar_t *dir = (wchar_t *)malloc(sizeof(wchar_t) * (n + 2));
    if (!dir) abort();
    wcscpy(dir, path);
    while (n > 0 && dir[n - 1] != L'\\' && dir[n - 1] != L'/' && dir[n - 1] != L':') n--;
    if (n == 0) wcscpy(dir, L".");
    else dir[n] = L'\0';
    return dir;
}

static unsigned long unique_counter(void)
{
    static LONG counter = 0;
    return (unsigned long)InterlockedIncrement(&counter);
}

/* Write to a unique temporary file in the target directory, then replace the target. */
int sctc_atomic_write(const wchar_t *path, const unsigned char *data, size_t len)
{
    wchar_t *dir = directory_of(path), tmp[MAX_PATH * 2];
    LARGE_INTEGER t;
    HANDLE h;
    int ok;
    QueryPerformanceCounter(&t);
    _snwprintf(tmp, sizeof(tmp) / sizeof(tmp[0]) - 1, L"%s%s.sctc-%lu-%llx-%lu.tmp", dir,
               (wcslen(dir) && dir[wcslen(dir) - 1] != L'\\' && dir[wcslen(dir) - 1] != L'/' && dir[wcslen(dir) - 1] != L':')
                   ? L"\\" : L"",
               (unsigned long)GetCurrentProcessId(), (unsigned long long)t.QuadPart, unique_counter());
    tmp[sizeof(tmp) / sizeof(tmp[0]) - 1] = L'\0';
    free(dir);
    h = CreateFileW(tmp, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return -1;
    ok = write_all(h, data, len) == 0 && FlushFileBuffers(h);
    CloseHandle(h);
    if (!ok || !MoveFileExW(tmp, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(tmp);
        return -1;
    }
    return 0;
}

/* Append one record under an exclusive lock on byte 0 (as sctc/cli.py append_record). */
int sctc_append_record(const wchar_t *path, const char *line)
{
    HANDLE h = CreateFileW(path, FILE_APPEND_DATA | GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    OVERLAPPED ov;
    int rc;
    if (h == INVALID_HANDLE_VALUE) return -1;
    memset(&ov, 0, sizeof(ov));
    if (!LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &ov)) { CloseHandle(h); return -1; }
    rc = write_all(h, (const unsigned char *)line, strlen(line));
    if (rc == 0 && !FlushFileBuffers(h)) rc = -1;
    UnlockFileEx(h, 0, 1, 0, &ov);
    CloseHandle(h);
    return rc;
}

/* ------------------------------------------------------------------ MINDTCT */
static wchar_t *mindtct_path(void)
{
    wchar_t module[MAX_PATH * 2], *dir, *path;
    DWORD n = GetModuleFileNameW(NULL, module, MAX_PATH * 2);
    if (n == 0 || n >= MAX_PATH * 2) return NULL;
    dir = directory_of(module);
    path = (wchar_t *)malloc(sizeof(wchar_t) * (wcslen(dir) + 16));
    if (!path) abort();
    wcscpy(path, dir);
    wcscat(path, L"mindtct.exe");
    free(dir);
    return path;
}

static int verify_mindtct(const wchar_t *path)
{
    unsigned char *data, digest[32];
    size_t len;
    char hex[65];
    int i;
    if (sctc_read_file(path, &data, &len, 64u << 20) != 0) return -1;
    sha256(data, len, digest);
    free(data);
    for (i = 0; i < 32; i++) sprintf(hex + 2 * i, "%02x", digest[i]);
    return strcmp(hex, MINDTCT_SHA256) == 0 ? 0 : -1;
}

static int run_mindtct(const wchar_t *exe, const wchar_t *image, const wchar_t *outbase)
{
    size_t cap = wcslen(exe) + wcslen(image) + wcslen(outbase) + 16;
    wchar_t *cmd = (wchar_t *)malloc(sizeof(wchar_t) * cap);
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    DWORD code = 1, wait;
    if (!cmd) abort();
    _snwprintf(cmd, cap - 1, L"\"%s\" \"%s\" \"%s\"", exe, image, outbase);
    cmd[cap - 1] = L'\0';
    memset(&si, 0, sizeof(si));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = NULL; si.hStdOutput = NULL; si.hStdError = NULL;
    memset(&pi, 0, sizeof(pi));
    if (!CreateProcessW(exe, cmd, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) { free(cmd); return -1; }
    free(cmd);
    wait = WaitForSingleObject(pi.hProcess, MINDTCT_TIMEOUT_MS);
    if (wait != WAIT_OBJECT_0) { TerminateProcess(pi.hProcess, 1); WaitForSingleObject(pi.hProcess, 1000); }
    else GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    return (wait == WAIT_OBJECT_0 && code == 0) ? 0 : -1;
}

static const wchar_t *MINDTCT_SUFFIXES[] = {L".brw", L".dm", L".hcm", L".lcm", L".lfm", L".min", L".qm", L".xyt", NULL};

static int make_work_dir(const wchar_t *near_file, wchar_t *out, size_t cap)
{
    wchar_t *dirs[2], temp[MAX_PATH + 1];
    int k;
    dirs[0] = directory_of(near_file);
    dirs[1] = NULL;
    if (GetTempPathW(MAX_PATH, temp)) dirs[1] = temp;
    for (k = 0; k < 2; k++) {
        LARGE_INTEGER t;
        const wchar_t *d = dirs[k];
        size_t n;
        if (!d) continue;
        n = wcslen(d);
        QueryPerformanceCounter(&t);
        _snwprintf(out, cap - 1, L"%s%s.sctc-mindtct-%lu-%llx-%lu", d,
                   (n && d[n - 1] != L'\\' && d[n - 1] != L'/' && d[n - 1] != L':') ? L"\\" : L"",
                   (unsigned long)GetCurrentProcessId(), (unsigned long long)t.QuadPart, unique_counter());
        out[cap - 1] = L'\0';
        if (CreateDirectoryW(out, NULL)) { free(dirs[0]); return 0; }
    }
    free(dirs[0]);
    out[0] = L'\0';
    return -1;
}

/* Image -> verification template (sctc.descriptor.template.extract with sctc.cli.source_dpi). */
int sctc_enroll_image(const wchar_t *image, const wchar_t *template_path, Template *t, char *err, size_t errlen)
{
    unsigned char *file = NULL, *pixels = NULL, *jpeg = NULL;
    size_t flen, jlen;
    int width, height, rc = -1, nraw, nsel, k;
    double dpi;
    wchar_t work[MAX_PATH * 2], jpg[MAX_PATH * 2], base[MAX_PATH * 2], path[MAX_PATH * 2], *exe = NULL;
    RawMinutia *raw = NULL;
    static RawMinutia selected[SCTC_MAX_MINUTIAE];
    unsigned char *xyt = NULL, *min = NULL;
    size_t xlen, mlen;
    work[0] = L'\0';
    jpg[0] = L'\0';
    exe = mindtct_path();
    if (!exe || verify_mindtct(exe) != 0) { snprintf(err, errlen, "missing_or_mismatched_mindtct"); goto done; }
    if (sctc_read_file(image, &file, &flen, 64u << 20) != 0) { snprintf(err, errlen, "unreadable_image"); goto done; }
    if (load_gray_image(file, flen, &pixels, &width, &height, &dpi, err, errlen) != 0) goto done;
    if (encode_jpeg_q100(pixels, width, height, &jpeg, &jlen) != 0) { snprintf(err, errlen, "jpeg_encoding"); goto done; }
    if (make_work_dir(template_path, work, sizeof(work) / sizeof(work[0])) != 0) { snprintf(err, errlen, "no_work_dir"); goto done; }
    _snwprintf(jpg, MAX_PATH * 2 - 1, L"%s\\image_mindtct.jpg", work); jpg[MAX_PATH * 2 - 1] = L'\0';
    _snwprintf(base, MAX_PATH * 2 - 1, L"%s\\converted", work); base[MAX_PATH * 2 - 1] = L'\0';
    {
        HANDLE h = CreateFileW(jpg, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
        int ok;
        if (h == INVALID_HANDLE_VALUE) { snprintf(err, errlen, "jpeg_write"); goto done; }
        ok = write_all(h, jpeg, jlen) == 0;
        CloseHandle(h);
        if (!ok) { snprintf(err, errlen, "jpeg_write"); goto done; }
    }
    if (run_mindtct(exe, jpg, base) != 0) { snprintf(err, errlen, "mindtct_failed"); goto done; }
    _snwprintf(path, MAX_PATH * 2 - 1, L"%s.xyt", base); path[MAX_PATH * 2 - 1] = L'\0';
    if (sctc_read_file(path, &xyt, &xlen, 16u << 20) != 0) { snprintf(err, errlen, "no_xyt"); goto done; }
    _snwprintf(path, MAX_PATH * 2 - 1, L"%s.min", base); path[MAX_PATH * 2 - 1] = L'\0';
    if (sctc_read_file(path, &min, &mlen, 16u << 20) != 0) min = NULL;
    xyt = (unsigned char *)realloc(xyt, xlen + 1); xyt[xlen] = '\0';
    if (min) { min = (unsigned char *)realloc(min, mlen + 1); min[mlen] = '\0'; }
    raw = (RawMinutia *)malloc(sizeof(RawMinutia) * SCTC_MAX_RAW);
    if (!raw) abort();
    nraw = parse_xyt((const char *)xyt, raw, SCTC_MAX_RAW);
    if (nraw < 0) { snprintf(err, errlen, "bad_xyt"); goto done; }
    if (min && add_types_from_min(raw, nraw, (const char *)min) != 0) { snprintf(err, errlen, "bad_min"); goto done; }
    /* extract_minutiae: first selection on the MINDTCT quality scale */
    nsel = select_minutiae(raw, nraw, MIN_QUALITY * 100.0, DEDUP_RADIUS * dpi / TARGET_DPI, selected);
    build_template(selected, nsel, dpi, t);
    rc = 0;
done:
    if (work[0]) {
        for (k = 0; MINDTCT_SUFFIXES[k]; k++) {
            _snwprintf(path, MAX_PATH * 2 - 1, L"%s\\converted%s", work, MINDTCT_SUFFIXES[k]);
            path[MAX_PATH * 2 - 1] = L'\0';
            DeleteFileW(path);
        }
        if (jpg[0]) DeleteFileW(jpg);
        RemoveDirectoryW(work);
    }
    free(file); free(pixels); free(jpeg); free(xyt); free(min); free(raw); free(exe);
    return rc;
}
