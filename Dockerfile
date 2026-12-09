# Use Ubuntu's patched Python 3.12 runtime; keep compilers in the build stage.
FROM ubuntu:24.04 AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
# CVE-2026-109518: refresh OS packages and reject vulnerable APT versions.
ARG SECURITY_REFRESH=2026-12-09
RUN apt-get -o Acquire::Retries=0 update && apt-get -o Acquire::Retries=0 upgrade -y \
    && apt-get -o Acquire::Retries=0 install -y --no-install-recommends \
        ca-certificates python3 libfreetype6 libfontconfig1 fonts-dejavu-core libstdc++6 libgomp1 \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' apt)" ge 2.8.4ubuntu0.1 \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libapt-pkg6.0t64)" ge 2.8.4ubuntu0.1 \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libc6)" ge '2.39-0ubuntu8.13' \
    && rm -rf /var/lib/apt/lists/*

FROM runtime AS builder
# CVE-2026-109518: refresh OS packages and reject vulnerable APT versions.
ARG SECURITY_REFRESH=2026-12-09
RUN apt-get -o Acquire::Retries=0 update \
    && apt-get -o Acquire::Retries=0 install -y --no-install-recommends build-essential python3-dev python3-venv \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' apt)" ge 2.8.4ubuntu0.1 \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libapt-pkg6.0t64)" ge 2.8.4ubuntu0.1 \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libc6)" ge '2.39-0ubuntu8.13' \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv
WORKDIR /build
COPY requirements.txt .
RUN pip install --upgrade pip setuptools wheel
RUN pip install -r requirements.txt
RUN pip check && pip uninstall -y pip wheel

FROM runtime
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv

COPY . .

# Preserve sklearn2pmml classpath filenames while updating verified Guava classes.
RUN python3 scripts/patch_guava.py --classpath /opt/venv/lib/python3.12/site-packages/sklearn2pmml/resources/classpath.txt /opt/venv/lib/python3.12/site-packages/sklearn2pmml/resources/guava-33.5.0-jre.jar

EXPOSE 8080 9090

ENV MONITORING_PORT=9090

CMD ["sh", "-c", "export SERVICE_NAME=${SERVICE_NAME:-predictor_models}; export READINESS_URL=${READINESS_URL:-http://127.0.0.1:8080/api/predictor_models/version}; export PROMETHEUS_MULTIPROC_DIR=${PROMETHEUS_MULTIPROC_DIR:-/tmp/prometheus_multiproc}; mkdir -p \"$PROMETHEUS_MULTIPROC_DIR\"; rm -f \"$PROMETHEUS_MULTIPROC_DIR\"/*.db; uvicorn --host ${MONITORING_HOST:-0.0.0.0} --port ${MONITORING_PORT:-9090} model_service_common.monitoring:monitoring_app & exec uvicorn --host 0.0.0.0 --port 8080 app:app"]
