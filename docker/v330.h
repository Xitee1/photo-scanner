/* Included in epkowa_ip.c, where the interpreter calls back for each USB transfer. */
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

/* Unlike sanei_usb_read_bulk, report a real timeout separately from a broken
   connection. Never change the global timeout or clear the endpoint on a poll. */
extern int v330_transfer(int fd, int input, unsigned char *data, int size, int timeout);

/* The interpreter has just one open device (g_epson). Only track FS G. */
static struct {
    int active, header, replied, timed_out;
    size_t pending, bytes;
} v330;

static int v330_command(int (*send)(void *, size_t), void *command, size_t size)
{
    int ok;
    if (size != 2 || memcmp(command, "\034G", 2))
        return send(command, size);

    memset(&v330, 0, sizeof v330);
    v330.active = 1;
    ok = send(command, size);
    v330.active = 0;
    fprintf(stderr, "V330 table: %zu bytes, %s\n", v330.bytes,
            !v330.bytes ? "not observed" : v330.replied ? "reply received" : "no reply");
    /* A reply after padding cannot make this image safe to use. */
    return ok && !v330.timed_out;
}

static void v330_written(size_t bytes)
{
    if (v330.active) {
        /* An eight-byte header and one or more contiguous writes. The plugin
           splits the payload at 65520 bytes, even inside a single command. */
        if (v330.header && v330.pending % 65520 == 0 && bytes && bytes <= 65520) {
            v330.pending += bytes;
        } else {
            v330.header = bytes == 8;
            v330.pending = 0;
        }
    }

    /* A large transfer ending in a short packet may need time to settle. */
    if (bytes > 60 * 1024 && bytes % 512) {
        struct timespec delay = {0, 20000000};
        while (nanosleep(&delay, &delay) < 0 && errno == EINTR)
            continue;
    }
}

static long long v330_ms(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec * 1000LL + now.tv_nsec / 1000000;
}

static void v330_recover(int fd)
{
    unsigned char zeros[512] = {0}, reply;
    long long end = v330_ms() + 10000;
    int left, count, sent = 0, received = 0;
    while (sent < 128 * 1024) {
        left = end - v330_ms();
        if (left <= 0)
            break;
        count = v330_transfer(fd, 0, zeros, sizeof zeros, left < 100 ? left : 100);
        if (count <= 0)
            break;
        sent += count;
        left = end - v330_ms();
        if (left <= 0)
            break;
        count = v330_transfer(fd, 1, &reply, 1, left < 25 ? left : 25);
        if (count == 1) {
            received = 1;
            break;
        }
        if (count != -ETIMEDOUT || sent % sizeof zeros)
            break;
    }
    fprintf(stderr, "V330 recovery: %s after %d zero bytes\n",
            received ? "reply received" : "no reply", sent);
}

/* Return -1 for a normal read. Other eight-byte headers precede e.g. 256,
   8192 or 512 bytes, none of which are whole six-byte columns. */
static int v330_read(int fd, void *buffer, size_t size)
{
    size_t bytes = v330.pending;
    int result;
    v330.header = 0;
    v330.pending = 0;
    if (v330.timed_out)
        return 0;
    if (size != 1 || bytes < 48 || bytes % 6)
        return -1;

    v330.bytes = bytes;
    result = v330_transfer(fd, 1, buffer, 1, 10000);
    v330.replied = result == 1;
    if (result == -ETIMEDOUT) {
        v330.timed_out = 1;
        v330_recover(fd);
    }
    return v330.replied;
}
