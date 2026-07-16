# Multi-stage build. The builder compiles the optional Cython LOB extension (a C
# toolchain is present here even though the developer host may lack one); the
# runtime image carries only the compiled artifacts and runtime dependencies.
FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml setup.py ./
COPY argus ./argus

RUN pip install --no-cache-dir --upgrade pip build && \
    pip install --no-cache-dir ".[dev]" && \
    python setup.py build_ext --inplace

FROM python:3.12-slim AS runtime

# libgomp is required by onnxruntime / numpy OpenMP kernels at run time.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /app/argus ./argus
COPY pyproject.toml Makefile ./
COPY scripts ./scripts

ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app
EXPOSE 8000 50051 9100

# Default command is overridden per service in docker-compose.yml.
CMD ["python", "-m", "argus.api.server"]
