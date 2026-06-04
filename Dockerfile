FROM python:3.11-slim

WORKDIR /app

# System deps: libgl1 required by opencv-python-headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
    libgl1-mesa-glx curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/data /app/logs /app/outputs /app/clips

ENV PYTHONUNBUFFERED=1
ENV DATABASE_URL=sqlite:////app/data/store_intelligence.db
ENV DB_PATH=/app/data/store_intelligence.db
ENV POS_CSV_PATH=/app/configs/POS_-_sample_transactions.csv
ENV STORE_LAYOUT_PATH=/app/configs/store_layout.json
ENV LOG_LEVEL=INFO

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -sf http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
