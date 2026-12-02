# Reproducible inference environment (owner: Haya).
#
# Build:  docker build -t har .
# Run:    docker run --rm -v /path/to/data:/data -v "$(pwd)/out:/out" -w /out har python /app/infer.py /data
#         -> results.txt and time.txt appear in ./out
FROM python:3.11-slim

# libgomp1: OpenMP runtime needed by the LightGBM / XGBoost wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# *_NUM_THREADS=1: we predict one sample at a time; thread start-up costs more than it saves.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY infer.py train.py ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY models/ ./models/

# Default: predict on a mounted /data and write outputs to the working directory.
CMD ["python", "/app/infer.py", "/data"]
