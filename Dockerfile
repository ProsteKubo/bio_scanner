FROM python:3.12-slim-bookworm

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libegl1 libgl1 libgles2 libglib2.0-0 libportaudio2 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
ENV PYTHONPATH=/app/src MPLCONFIGDIR=/tmp/matplotlib
RUN python -m bio_scanner.download_model && chmod 0644 models/hand_landmarker.task
RUN python -m bio_scanner.download_model --pose && chmod 0644 models/rtmpose-hand.onnx

USER 10001
RUN python -c 'from PIL import Image; from bio_scanner.detection import MediaPipeDetector, model_path; detector = MediaPipeDetector(model_path()); assert detector.detect(Image.new("RGB", (256, 256))) == []; detector.close()'
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "bio_scanner.web:app", "--host", "0.0.0.0", "--port", "8000"]
