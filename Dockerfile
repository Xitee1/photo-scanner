FROM debian:trixie-slim AS driver
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl gettext libltdl-dev libpng-dev \
    libsane-dev libusb-1.0-0-dev libxml2-dev patch pkg-config
COPY docker/ /build/docker/
RUN /build/docker/build-driver.sh

FROM debian:trixie-slim AS model
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl
# Orientation model (MIT licence): github.com/duartebarbosadev/deep-image-orientation-detection
RUN curl -fsSL --retry 3 -o /orientation.onnx \
    https://github.com/duartebarbosadev/deep-image-orientation-detection/releases/download/v2/orientation_model_v2_0.9882.onnx \
    && echo "cffe911c1dff47fbfbbd90110aaab9c07134645c460d35b3ae8832079bea91ba  /orientation.onnx" | sha256sum -c - \
    && curl -fsSL --retry 3 -o /orientation.LICENSE \
    https://raw.githubusercontent.com/duartebarbosadev/deep-image-orientation-detection/v2/LICENSE

FROM python:3.13-slim-trixie
LABEL org.opencontainers.image.source="https://github.com/Xitee1/photo-scanner" \
    org.opencontainers.image.licenses="GPL-3.0-or-later"
# Cameras are left out, and backends must not search the network. The app opens network scanners
# with airscan by their address, for this it does not have to be in the list.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libarchive-tools libltdl7 libpng16-16t64 libsane1 libsane-common libusb-1.0-0 libxml2 \
        sane-airscan \
    && rm -rf /var/lib/apt/lists/* \
    && sed -i -E '/^(qcam|v4l|escl|dell1600n_net)$/d' /etc/sane.d/dll.conf \
    && rm /etc/sane.d/dll.d/airscan \
    && sed -i 's/^#discovery = enable/discovery = disable/' /etc/sane.d/airscan.conf \
    && sed -i 's/^net autodiscovery/#&/' /etc/sane.d/*.conf \
    && echo 'networking=no' >> /etc/sane.d/pixma.conf
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY --from=driver /out/ /
COPY --from=model /orientation.onnx /orientation.LICENSE /usr/share/photo-scanner/
COPY docker/test-scanner/ /usr/share/photo-scanner/test-scanner/

WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src/ src/
RUN uv sync --frozen --no-dev --no-editable

# onnxruntime would report its use to Microsoft otherwise.
ENV ORT_DISABLE_TELEMETRY=1
EXPOSE 8330
CMD ["photo-scanner"]
