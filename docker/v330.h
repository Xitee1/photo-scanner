/* Included in epkowa_ip.c, where the interpreter calls back for each USB transfer. */
#include <errno.h>
#include <time.h>

static void v330_written(size_t bytes)
{
    /* A large transfer ending in a short packet may need time to settle. */
    if (bytes > 60 * 1024 && bytes % 512) {
        struct timespec delay = {0, 20000000};
        while (nanosleep(&delay, &delay) < 0 && errno == EINTR)
            continue;
    }
}
