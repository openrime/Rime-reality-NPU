#ifndef OPENNPU_LIFECYCLE_H
#define OPENNPU_LIFECYCLE_H

/* All hardware clients lock the same inode BEFORE opening UIO or DMA devices.
 * Do not silently switch to a per-user lock when the deployment is inaccessible. */
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

static inline const char *opennpu_state_dir(void) {
    const char *dir = getenv("OPENNPU_STATE_DIR");
    return dir && *dir ? dir : "/run/opennpu";
}

static inline bool opennpu_state_path(char path[PATH_MAX], const char *file) {
    const char *dir = opennpu_state_dir();
    int n = snprintf(path, PATH_MAX, "%s/%s", dir, file);
    if (*dir == '/' && n > 0 && n < PATH_MAX) return true;
    fprintf(stderr, "ERROR: invalid OPENNPU_STATE_DIR (absolute path required)\n");
    return false;
}

static inline bool opennpu_no_marker(const char *file) {
    char path[PATH_MAX];
    struct stat st;
    if (!opennpu_state_path(path, file)) return false;
    if (lstat(path, &st) < 0 && errno == ENOENT) return true;
    fprintf(stderr, "ERROR: DMA quarantine or inaccessible state at %s\n", path);
    return false;
}

/* The board scripts alone publish the deployment. A delegated client can
 * lock the existing inode but cannot replace it or the ownership record. */
static inline bool opennpu_deployment_valid(void) {
    const char *dir = opennpu_state_dir();
    struct stat st;
    char path[PATH_MAX];
    if ((strcmp(dir, "/run/opennpu") && strcmp(dir, "/run/lock/opennpu")) ||
        lstat(dir, &st) || !S_ISDIR(st.st_mode) || st.st_uid || st.st_gid ||
        (st.st_mode & 07777) != 0755 ||
        !opennpu_state_path(path, "deployment_record.json") ||
        lstat(path, &st) || !S_ISREG(st.st_mode) || st.st_uid || st.st_gid ||
        (st.st_mode & 07777) != 0644 || st.st_nlink != 1 || st.st_size <= 0) {
        fprintf(stderr, "ERROR: missing or unsafe OpenNPU board deployment\n");
        return false;
    }
    return true;
}

/* A parent process keeps the lock across its entire sequence. Its child must inherit
 * the same open file description, not merely a flag saying it is locked.
 * Verify inode + exclusive flock even for inherited descriptors. Children
 * must close only (never LOCK_UN, which unlocks the parent's description).
 * The chain has its own recovery path for dma_uncertain.marker. */
static inline int opennpu_lifecycle_acquire(const char *mock_path, bool chain) {
    char path[PATH_MAX];
    const char *inherited = mock_path ? NULL : getenv("OPENNPU_HW_LOCK_FD");
    if (!mock_path && (!opennpu_deployment_valid() ||
                       !opennpu_state_path(path, "hw.lock"))) return -1;
    const char *lock = mock_path ? mock_path : path;
    int fd;
    if (inherited) {
        char *end = NULL;
        errno = 0;
        long n = strtol(inherited, &end, 10);
        if (errno || !end || *end || n < 3 || n > INT_MAX) {
            fprintf(stderr, "ERROR: invalid inherited board lock descriptor\n");
            return -1;
        }
        fd = (int)n;
    } else {
        /* Only board setup creates the real lock in its root-owned parent. */
        fd = open(lock, (mock_path ? O_CREAT : 0) | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    }
    struct stat a, b;
    if (fd < 0 || fstat(fd, &a) || !S_ISREG(a.st_mode) || lstat(lock, &b) ||
        (!mock_path && (a.st_nlink != 1 || (a.st_mode & 07777) != 0600)) ||
        a.st_dev != b.st_dev || a.st_ino != b.st_ino || flock(fd, LOCK_EX | LOCK_NB)) {
        fprintf(stderr, "ERROR: board lock %s already held or invalid (%s)\n", lock, strerror(errno));
        if (fd >= 0 && !inherited) (void)close(fd);
        return -1;
    }
    /* Preserve unresolved quarantine evidence across upgrades. New writes use
     * the sole group-writable subdirectory. */
    if (!mock_path && (!opennpu_no_marker("dma_uncertain.marker") ||
                       !opennpu_no_marker("dma_uncertain.json") ||
                       (!chain && !opennpu_no_marker("markers/dma_uncertain.marker")) ||
                       (!inherited && !opennpu_no_marker("markers/dma_uncertain.json")))) {
        (void)close(fd);
        return -1;
    }
    return fd;
}
#endif
