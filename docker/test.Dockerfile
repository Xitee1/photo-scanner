# The finished image with what the tests need. See "Development" in the README.
ARG IMAGE=photo-scanner
FROM ${IMAGE}
RUN apt-get update && apt-get install -y --no-install-recommends strace
RUN uv sync --frozen --only-group dev --inexact
ENV ALL_TESTS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /tests
CMD ["pytest", "-p", "no:cacheprovider", "-n", "auto", "--maxprocesses", "4"]
