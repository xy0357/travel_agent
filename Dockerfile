# syntax=docker/dockerfile:1
FROM node:24-bookworm-slim AS web-builder
WORKDIR /build

COPY web/package.json web/package-lock.json ./web/
RUN npm --prefix web ci

COPY .mcp/rail/package.json .mcp/rail/package-lock.json ./.mcp/rail/
RUN npm --prefix .mcp/rail ci --omit=dev

COPY .mcp/osm/package.json .mcp/osm/package-lock.json ./.mcp/osm/
RUN npm --prefix .mcp/osm ci --omit=dev

COPY .mcp/flyai/package.json .mcp/flyai/package-lock.json ./.mcp/flyai/
RUN npm --prefix .mcp/flyai ci --omit=dev

RUN npm install -g open-meteo-mcp-server@2.5.3

COPY web/ ./web/
RUN npm --prefix web run build

FROM python:3.12-slim-bookworm AS runtime
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends tzdata libatomic1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=web-builder /usr/local/bin/node /usr/local/bin/node
COPY --from=web-builder /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN chmod +x /usr/local/lib/node_modules/open-meteo-mcp-server/dist/index.js \
    && ln -sf /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -sf /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && ln -sf /usr/local/lib/node_modules/open-meteo-mcp-server/dist/index.js /usr/local/bin/open-meteo-mcp-server \
    && node --version \
    && test -x /usr/local/bin/open-meteo-mcp-server

COPY requirements.lock ./
RUN python -m pip install --no-cache-dir --require-hashes -r requirements.lock

COPY agent/ ./agent/
COPY config/ ./config/
COPY scripts/ ./scripts/
COPY migrations/ ./migrations/
COPY web/src/data/china-regions.json ./web/src/data/china-regions.json
COPY --from=web-builder /build/web/dist ./web/dist
COPY --from=web-builder /build/.mcp/rail ./.mcp/rail
COPY --from=web-builder /build/.mcp/osm ./.mcp/osm
COPY --from=web-builder /build/.mcp/flyai ./.mcp/flyai

# Linux hosts bind-mounting ./data, ./runs, ./artifacts should ensure those
# directories are writable by appuser (UID/GID 1000, or run with matching --user).
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data /app/runs /app/artifacts \
    && chown -R appuser:appuser /app

USER appuser
ENV PYTHONUNBUFFERED=1 TZ=Asia/Shanghai
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:8000/api/health', timeout=4).read()" || exit 1

CMD ["python", "-m", "uvicorn", "agent.web.app:app", "--host", "0.0.0.0", "--port", "8000"]
