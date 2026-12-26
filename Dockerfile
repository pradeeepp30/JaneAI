FROM python:3.12.12-slim-bookworm AS base
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 ca-certificates && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PATH="/opt/venv/bin:$PATH"

FROM base AS build
ARG TORCH_FLAVOR=cpu
RUN python -m venv /opt/venv && pip install --no-cache-dir pip==25.3 setuptools==80.9.0 wheel==0.45.1
COPY deploy/cpu.txt deploy/cu121.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip pip install --timeout 120 --retries 6 -r /tmp/${TORCH_FLAVOR}.txt numpy==1.26.4
COPY deploy/requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip pip install --timeout 120 --retries 6 -r /tmp/requirements.txt && pip check

FROM base AS runtime
WORKDIR /app
RUN mkdir /state && chown 10001:10001 /state && chmod 700 /state
COPY --from=build /opt/venv /opt/venv
COPY src/ ./src/
COPY config/ ./config/
COPY deploy/ ./deploy/
ENV HOME=/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_CACHE=/models/hub TORCH_HOME=/tmp/torch MPLCONFIGDIR=/tmp/mpl JANE_CASE_DB=/state/jane-cases.sqlite3
RUN python -m deploy.portable
USER 10001:10001
RUN python -c "from src.api.server import app; from src.models.edit_ensemble import read_edit_ensemble; read_edit_ensemble()"
CMD ["python","-m","deploy.preflight"]
