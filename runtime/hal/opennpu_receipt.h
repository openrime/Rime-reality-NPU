#ifndef OPENNPU_RECEIPT_H
#define OPENNPU_RECEIPT_H

/* POSIX.1-2008. A failed write must never truncate the preceding receipt.
 * Restrict destinations to regular files, preserving pipes via stdout only. */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Unavailable power and rates must be JSON null, including in raw receipts.
 * Call after selecting the C numeric locale. Preserve the field precision. */
static inline const char *opennpu_power_metric(char buf[64], bool measured, double value, int digits) {
    if (!measured || !isfinite(value) || value <= 0.0) return "null";
    int n = snprintf(buf, 64, "%.*f", digits, value);
    if (n >= 64 || (n > 0 && strtod(buf, NULL) == 0.0))
        n = snprintf(buf, 64, "%.12g", value);
    return n > 0 && n < 64 ? buf : "null";
}

typedef struct {
    FILE *stream;
    const char *path;
    char *staging;
    int parent;
} opennpu_receipt_t;

static inline bool opennpu_receipt_open(opennpu_receipt_t *out, const char *path) {
    *out = (opennpu_receipt_t){.path = path, .stream = stdout, .parent = -1};
    if (!path || !*path) return true;
    struct stat st;
    if (lstat(path, &st) == 0 ? !S_ISREG(st.st_mode) : errno != ENOENT) return false;
    const char *slash = strrchr(path, '/');
    const char name[] = ".opennpu-receipt.XXXXXX";
    size_t dirlen = slash ? (size_t)(slash + 1 - path) : 0U;
    char *tmp = malloc(dirlen + sizeof(name));
    if (!tmp) return false;
    memcpy(tmp, path, dirlen);
    tmp[dirlen] = '\0';
    int dir = open(dirlen ? tmp : ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir < 0) {
        free(tmp);
        return false;
    }
    memcpy(tmp + dirlen, name, sizeof(name));
    int fd = mkstemp(tmp);
    if (fd < 0 || !(out->stream = fdopen(fd, "wb"))) {
        if (fd >= 0) {
            (void)close(fd);
            (void)unlink(tmp);
        }
        (void)close(dir);
        free(tmp);
        return false;
    }
    out->parent = dir;
    out->staging = tmp;
    return true;
}

static inline bool opennpu_receipt_finish(opennpu_receipt_t *out) {
    FILE *fp = out->stream;
    bool ok = !ferror(fp) && fflush(fp) == 0;
    if (!out->staging) return ok;
    ok = ok && fsync(fileno(fp)) == 0;
    if (fclose(fp) != 0) ok = false;
    if (ok && rename(out->staging, out->path) == 0) {
        ok = fsync(out->parent) == 0;
    } else {
        ok = false;
        (void)unlink(out->staging);
    }
    if (close(out->parent) != 0) ok = false;
    free(out->staging);
    return ok;
}
#endif
