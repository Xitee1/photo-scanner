# The finished image with what the tests need. See "Development" in the README.
ARG IMAGE=photo-scanner
FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv
FROM ${IMAGE}
RUN apt-get update && apt-get install -y --no-install-recommends chromium strace
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --only-group dev --inexact
ENV ALL_TESTS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /tests
CMD ["pytest", "-p", "no:cacheprovider", "-n", "auto", "--maxprocesses", "4", "--durations=0"]
