FROM debian:trixie-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc g++ libc6-dev rustc cargo golang-go make \
        python3 python3-venv ca-certificates git nodejs \
    && rm -rf /var/lib/apt/lists/*

# Install before the runner disables networking. The workspace copy omits .venv.
RUN python3 -m venv /opt/test-env
ENV PATH="/opt/test-env/bin:${PATH}" HOME=/tmp
COPY requirements.txt requirements-web.txt /opt/requirements/
RUN python3 -m pip install --no-cache-dir -r /opt/requirements/requirements-web.txt \
    && python3 -m pip check

# Smoke-test the interpreter and tools as the runner's unprivileged user.
USER 65534:65534
RUN python3 -c 'import certifi, dotenv, httpx, huggingface_hub, openai, PIL, uvicorn; from fastapi.testclient import TestClient' \
    && git --version && node --version && go version
