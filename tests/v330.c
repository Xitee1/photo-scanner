/* cc -std=gnu89 -Wall -Wextra -Werror tests/v330.c -o /tmp/v330-test */
#include <assert.h>
#include <time.h>

static long now;

static int fake_time(clockid_t clock, struct timespec *value)
{
    assert(clock == CLOCK_MONOTONIC);
    value->tv_sec = now / 1000;
    value->tv_nsec = now % 1000 * 1000000;
    return 0;
}

static int fake_sleep(const struct timespec *delay, struct timespec *rest)
{
    (void)rest;
    assert(delay->tv_sec == 0 && delay->tv_nsec == 20000000);
    now += 20;
    return 0;
}

#define clock_gettime fake_time
#define nanosleep fake_sleep
#include "../docker/v330.h"

static int missing, sent, polls, slow, disconnected;
static size_t table;

int v330_transfer(int fd, int input, unsigned char *data, int size, int timeout)
{
    int i;
    assert(fd == 7 && timeout > 0);
    if (!input) {
        assert(size == 512 && timeout <= 100 && sent == 512 * polls);
        for (i = 0; i < size; i++)
            assert(data[i] == 0);
        sent += size;
        if (slow)
            now += timeout - 1;
        return size;
    }

    assert(size == 1);
    if (!sent)
        assert(timeout == 10000);
    else {
        assert(timeout <= 25);
        polls++;
    }
    if (disconnected)
        return -EIO;
    if (sent < missing) {
        now += timeout;
        return -ETIMEDOUT;
    }
    *data = 6;
    return 1;
}

static int start(void *command, size_t size)
{
    unsigned char reply = 0;
    size_t left;
    int received;
    assert(size == 2 && !memcmp(command, "\034G", 2));
    sent = polls = 0;
    v330_written(8);
    v330_written(8192);
    assert(v330_read(7, &reply, 1) == -1);
    v330_written(8);
    v330_written(512);
    assert(v330_read(7, &reply, 1) == -1);
    v330_written(8);
    for (left = table; left > 65520; left -= 65520)
        v330_written(65520);
    v330_written(left);
    received = v330_read(7, &reply, 1);
    assert(v330.bytes == table);
    assert(received == (!disconnected && !missing));
    assert(reply == (received ? 6 : 0));
    /* Even a plugin reporting success must never save a scan after padding. */
    return received || missing;
}

static int scan(void)
{
    now = 0;
    return v330_command(start, "\034G", 2);
}

int main(void)
{
    table = 60000;
    assert(scan() && !now && !sent);
    table = 64512;  /* ends on a packet boundary */
    assert(scan() && !now && !sent);
    table = 124128;
    assert(scan() && now == 20 && !sent);
    disconnected = 1;
    assert(!scan() && !sent && !v330.timed_out);
    disconnected = 0;
    missing = 496;
    assert(!scan() && sent == 512 && polls == 1 && v330.timed_out);
    table = 115392;
    missing = 4096;
    assert(!scan() && sent == 4096 && polls == 8);
    missing = 200000;
    assert(!scan() && sent == 131072 && polls == 256 && now <= 20020);
    slow = 1;
    assert(!scan() && sent < 131072 && now == 20020);
    missing = 0;
    assert(scan() && !sent && !v330.timed_out);
    return 0;
}
