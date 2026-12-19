# syntax=docker/dockerfile:1
# RoadGuard AI API. Build from app/backend:
#   docker build -t roadguard-api .
# Real inference needs the Ultralytics runtime (CPU torch, roughly 1 GB more):
#   docker build --build-arg INSTALL_INFERENCE=true -t roadguard-api .

ARG PYTHON_IMAGE=python:3.13-slim

FROM ${PYTHON_IMAGE} AS build
ARG INSTALL_INFERENCE=false
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock && pip check
RUN if [ "$INSTALL_INFERENCE" = "true" ]; then \
      pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
      && pip install "ultralytics>=8.3,<9" ; \
    fi

FROM ${PYTHON_IMAGE} AS runtime
# OpenCV (pulled in by Ultralytics) needs these shared libraries at runtime.
ARG INSTALL_INFERENCE=false
RUN if [ "$INSTALL_INFERENCE" = "true" ]; then \
      apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
      && rm -rf /var/lib/apt/lists/* ; \
    fi
RUN groupadd --system --gid 10001 app && useradd --system --uid 10001 --gid app --home /srv app \
    && mkdir -p /data/uploads /models && chown -R app:app /data
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    ROADGUARD_UPLOAD_DIR=/data/uploads YOLO_CONFIG_DIR=/tmp/ultralytics
WORKDIR /srv
COPY --chown=app:app alembic.ini ./
COPY --chown=app:app migrations ./migrations
COPY --chown=app:app app ./app
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "--factory", "app.main:create_app", "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips", "*", "--no-server-header"]
