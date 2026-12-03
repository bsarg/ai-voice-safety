# Pinned by multi-arch manifest digest (docker.io/library/python:3.12-slim-bookworm).
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

LABEL org.opencontainers.image.title="Aegis Voice Safety"
LABEL org.opencontainers.image.description="Deterministic, fail-closed safety verification for autonomous voice agents"
LABEL org.opencontainers.image.version="1.0.0"
LABEL org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PYTHONHASHSEED=0

WORKDIR /app
RUN useradd --create-home --uid 10001 aegis && mkdir -p /app/out && chown -R aegis:aegis /app

COPY --chown=aegis:aegis src/ /app/src/
COPY --chown=aegis:aegis policies/ /app/policies/
COPY --chown=aegis:aegis models/ /app/models/

USER aegis

# Zero third-party runtime dependencies: no pip install step, no network at run time.
ENTRYPOINT ["python", "-m", "aegis"]
CMD ["demo", "--calls", "5000", "--workers", "2", "--out", "/app/out"]
