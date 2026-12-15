FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TESSERACT_CMD=/usr/bin/tesseract \
    OCR_LANGUAGE=eng \
    PORT=10000

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-osd \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && command -v tesseract \
    && tesseract --version \
    && tesseract --list-langs

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py cli.py ./
COPY config ./config
COPY src ./src
COPY sample_data ./sample_data
COPY templates ./templates
COPY static ./static

RUN python -c "from src.config import load_settings; from src.ocr.ocr_engine import ocr_status, _resolve_tesseract_cmd; s = load_settings(); cmd = _resolve_tesseract_cmd(s); st = ocr_status(s); print('BUILD_OCR_CHECK:', cmd, st); assert cmd == '/usr/bin/tesseract' and st['available'], st"

RUN useradd --create-home --shell /bin/sh appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 10000

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 4 --timeout 180 app:app"]
