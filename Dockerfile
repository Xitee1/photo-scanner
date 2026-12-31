# The versions are fixed, so that the same commit always makes the same app.
FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979 AS driver
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl gettext libltdl-dev libpng-dev \
    libsane-dev libusb-1.0-0-dev libxml2-dev patch pkg-config
COPY docker/ /build/docker/
RUN /build/docker/build-driver.sh

FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979 AS model
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl unzip
# Orientation model (MIT licence): github.com/duartebarbosadev/deep-image-orientation-detection
RUN curl -fsSL --retry 3 -o /orientation.onnx \
    https://github.com/duartebarbosadev/deep-image-orientation-detection/releases/download/v2/orientation_model_v2_0.9882.onnx \
    && echo "cffe911c1dff47fbfbbd90110aaab9c07134645c460d35b3ae8832079bea91ba  /orientation.onnx" | sha256sum -c - \
    && curl -fsSL --retry 3 -o /orientation.LICENSE \
    https://raw.githubusercontent.com/duartebarbosadev/deep-image-orientation-detection/v2/LICENSE
# Text models of PaddleOCR (Apache licence 2.0), RapidOCR has them in its package.
RUN curl -fsSL --retry 3 -o /rapidocr.zip \
    https://files.pythonhosted.org/packages/95/6b/9867b4316ef83931a631470c9a79145a4f1206866085363b012b7bf58c75/rapidocr-3.10.1-py3-none-any.whl \
    && echo "2ee479ab844a802aaffb22b8dd3ae05b5a5f73094578cfdd533c16bf8431a31d  /rapidocr.zip" | sha256sum -c - \
    && unzip -q /rapidocr.zip -d /rapidocr \
    && cd /rapidocr/rapidocr/models \
    && mv PP-OCRv6_det_small.onnx /text-detection.onnx \
    && mv ch_ppocr_mobile_v2.0_cls_mobile.onnx /text-direction.onnx \
    && mv PP-OCRv6_rec_small.onnx /text-recognition.onnx \
    && mv /rapidocr/rapidocr-3.10.1.dist-info/licenses/LICENSE /text.LICENSE

FROM python:3.13-slim-trixie@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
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
COPY --from=driver /out/ /
COPY --from=model /*.onnx /*.LICENSE /usr/share/photo-scanner/
COPY docker/test-scanner/ /usr/share/photo-scanner/test-scanner/

WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock README.md ./
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project
COPY src/ src/
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

EXPOSE 8330
HEALTHCHECK --interval=1m --timeout=10s --start-period=1m --start-interval=2s \
    CMD ["python", "-m", "photo_scanner.health"]
CMD ["photo-scanner"]
