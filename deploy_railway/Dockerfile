FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    TORCH_NUM_THREADS=2 \
    PORT=8000

WORKDIR /app

# Runtime shared libraries required by opencv-python-headless & PyTorch CPU OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy standalone server and bundled checkpoint (if included in build context)
COPY app_standalone.py ./
COPY ai_sentinel_bun[d]le.pth* ./

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app_standalone:app --host 0.0.0.0 --port ${PORT:-8000}"]
