# Use Ubuntu's patched Python 3.12 runtime; keep compilers in the build stage.
FROM ubuntu:24.04 AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
# CVE-2026-109518: refresh OS packages and reject vulnerable APT versions.
ARG SECURITY_REFRESH=2026-12-23
RUN apt-get -o Acquire::Retries=0 update && apt-get -o Acquire::Retries=0 upgrade -y \
    && apt-get -o Acquire::Retries=0 install -y --no-install-recommends \
        ca-certificates python3 libfreetype6 libfontconfig1 fonts-dejavu-core libstdc++6 libgomp1 \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' apt)" ge 2.8.4ubuntu0.1 \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libapt-pkg6.0t64)" ge 2.8.4ubuntu0.1 \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libc6)" ge '2.39-0ubuntu8.13' \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' perl-base)" ge '5.38.2-3.2ubuntu0.9' \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libpython3.12-minimal)" ge '3.12.3-1ubuntu0.19' \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libpython3.12-stdlib)" ge '3.12.3-1ubuntu0.19' \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' python3.12)" ge '3.12.3-1ubuntu0.19' \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' python3.12-minimal)" ge '3.12.3-1ubuntu0.19' \
    && rm -rf /var/lib/apt/lists/*

FROM runtime AS builder
# CVE-2026-109518: refresh OS packages and reject vulnerable APT versions.
ARG SECURITY_REFRESH=2026-12-23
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

# CVE-2026-150246: account-management tools are unused by the fixed runtime.
# Keep identity files and package inventory; reject unrelated removal cascades.
RUN set -eu; \
    removals="$(apt-get -s --allow-remove-essential purge login passwd | awk '/^(Remv|Purg) / {print $2}')"; \
    for package in $removals; do \
        case "$package" in login|passwd|adduser|dirmngr|gnupg) ;; *) echo "Unexpected package removal: $package" >&2; exit 1 ;; esac; \
    done; \
    apt-get purge -y --allow-remove-essential login passwd; \
    test -z "$(dpkg --audit)"; \
    test -s /etc/passwd && test -s /etc/group; \
    dpkg-query -W base-passwd >/dev/null; \
    ! dpkg-query -W login >/dev/null 2>&1; \
    ! dpkg-query -W passwd >/dev/null 2>&1; \
    test ! -e /usr/bin/passwd && test ! -e /usr/bin/login && test ! -e /bin/login
