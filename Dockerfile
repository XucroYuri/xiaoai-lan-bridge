ARG PYTHON_IMAGE=python:3.12-slim
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /opt/xiaoai-lan-bridge
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN pip install --no-cache-dir .

WORKDIR /app
USER 1000:1000
ENTRYPOINT ["xiaoai-lan", "--config", "/app/bridge.toml"]
CMD ["run"]
