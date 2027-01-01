// madvise_log.c: a library for LD_PRELOAD that writes one line on standard error for each read-ahead hint (MADV_WILLNEED) that the program gives the kernel:
//
//     [hint] <address in hexadecimal> <bytes> <what the kernel answered: 0, or the errno> <pages of the range that were in RAM before the hint> <page faults of the process before it>
//
// and passes every call on. The kernel refuses an address that is not a page's (EINVAL), and a hint for pages that are in RAM already asks for nothing. The faults, of all the threads
// since the start, tell whether a mapped file was read between two hints. expert_hints.py, beside it, builds it and reads the lines.
//
//     cc -O2 -shared -fPIC -o madvise_log.so madvise_log.c
#define _GNU_SOURCE
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

enum { PAGES_A_CALL = 1024 };

// The pages of the range that are in RAM (mincore), the ones that it only touches included; -1 when the kernel does not say.
static long resident(uintptr_t address, size_t bytes) {
    const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t end = address + bytes;
    unsigned char here[PAGES_A_CALL];
    long count = 0;
    for (uintptr_t at = address & ~(page - 1); at < end; at += PAGES_A_CALL * page) {
        const size_t length = end - at < PAGES_A_CALL * page ? end - at : PAGES_A_CALL * page;
        if (mincore((void *) at, length, here) != 0) {
            return -1;
        }
        for (size_t i = 0; i < (length + page - 1) / page; i++) {
            count += here[i] & 1;
        }
    }
    return count;
}

// The system call, with its line in the log for a hint; errno is the call's.
static int advise(void * address, size_t bytes, int advice) {
    if (advice != MADV_WILLNEED) {
        return (int) syscall(SYS_madvise, address, bytes, advice);
    }
    const int kept = errno;
    const long before = resident((uintptr_t) address, bytes);
    struct rusage used;
    getrusage(RUSAGE_SELF, &used);
    const int answer = (int) syscall(SYS_madvise, address, bytes, advice);
    const int error = answer == 0 ? 0 : errno;
    char line[128];
    const int length = snprintf(line, sizeof line, "[hint] %llx %zu %d %ld %ld\n", (unsigned long long) (uintptr_t) address, bytes, error, before, used.ru_minflt + used.ru_majflt);
    if (length > 0 && write(2, line, (size_t) length) < 0) {
        // a log that cannot be written has no line, and the reader finds that out
    }
    errno = error ? error : kept;
    return answer;
}

int madvise(void * address, size_t bytes, int advice) {
    return advise(address, bytes, advice);
}

// The same hint by its POSIX name (POSIX_MADV_WILLNEED is MADV_WILLNEED on Linux). It returns the error, and POSIX_MADV_DONTNEED does nothing, as in glibc.
int posix_madvise(void * address, size_t bytes, int advice) {
    return advice == POSIX_MADV_DONTNEED || advise(address, bytes, advice) == 0 ? 0 : errno;
}
