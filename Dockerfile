FROM docker.io/library/ubuntu:22.04 AS nfiq2
ADD https://github.com/usnistgov/NFIQ2/releases/download/v2.3.0/nfiq2_2.3.0-1_ubuntu22_amd64.deb /tmp/nfiq2.deb
RUN echo "d1c1a24a3c791d7b953c6ff180642de54cce1d3c77a68705ce80a0a7d894f063  /tmp/nfiq2.deb" | sha256sum -c - \
    && apt-get update \
    && apt-get install -y --no-install-recommends /tmp/nfiq2.deb \
    && mkdir /nfiq2-compat \
    && cp -L /usr/lib/x86_64-linux-gnu/libjpeg.so.8 /usr/lib/x86_64-linux-gnu/libtiff.so.5 /nfiq2-compat/

FROM docker.io/library/maven:3.9.9-eclipse-temurin-17 AS matcher
WORKDIR /build
COPY src/bio_scanner/matching/java/ .
RUN mvn -q -B package

FROM python:3.12-slim-bookworm

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libegl1 libgl1 libgles2 libglib2.0-0 libportaudio2 \
        libdb5.3++ libdeflate0 libjbig0 libopenjp2-7 libpng16-16 libwebp7 chromium \
    && rm -rf /var/lib/apt/lists/*
COPY --from=nfiq2 /usr/local/nfiq2 /usr/local/nfiq2
COPY --from=nfiq2 /nfiq2-compat /usr/local/nfiq2/libexec
RUN printf '%s\n' '#!/bin/sh' 'LD_LIBRARY_PATH=/usr/local/nfiq2/libexec exec /usr/local/nfiq2/bin/nfiq2 "$@"' \
        > /usr/local/bin/nfiq2 \
    && chmod 755 /usr/local/bin/nfiq2 \
    && nfiq2 | grep -F 'NFIQ 2: 2.3.0'
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 && rm -rf /var/lib/apt/lists/*
RUN apt-get update && apt-get install -y --no-install-recommends haproxy && rm -rf /var/lib/apt/lists/*
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless && rm -rf /var/lib/apt/lists/*
COPY --from=matcher /build/target/matcher.jar /opt/bio-matcher/matcher.jar
COPY src/ src/
ENV PYTHONPATH=/app/src MPLCONFIGDIR=/tmp/matplotlib XDG_CONFIG_HOME=/tmp/chromium-config XDG_CACHE_HOME=/tmp/chromium-cache
RUN python -m bio_scanner.datasets.download_model && chmod 0644 models/hand_landmarker.task
RUN python -m bio_scanner.datasets.download_model --pose && chmod 0644 models/rtmpose-hand.onnx
RUN python -m bio_scanner.datasets.download_model --enhancement && chmod 0644 models/fsrcnn_x2.onnx

USER 10001
RUN python -c 'from PIL import Image; from bio_scanner.core.detection import MediaPipeDetector, model_path; detector = MediaPipeDetector(model_path()); assert detector.detect(Image.new("RGB", (256, 256))) == []; detector.close()'
EXPOSE 8000
CMD ["bash", "/app/src/bio_scanner/app/start-server.sh"]
