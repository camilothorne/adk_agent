FROM python:3.13-slim AS mona-builder

RUN apt-get update \
    && apt-get install --no-install-recommends -y build-essential bison flex ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fL "https://www.brics.dk/mona/download/mona-1.4-18.tar.gz" -o /tmp/mona.tar.gz \
    && tar -xzf /tmp/mona.tar.gz -C /tmp \
    && cd /tmp/mona-1.4 \
    && ./configure --prefix=/opt/mona \
    && make -j"$(nproc)" \
    && make install-strip

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GOOGLE_GENAI_USE_VERTEXAI=TRUE \
    ADK_FORCE_LOCAL_STORAGE=1

RUN apt-get update \
    && apt-get install --no-install-recommends -y libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=mona-builder /opt/mona/bin/mona /usr/local/bin/mona
RUN mona -h >/dev/null

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY query_companion/ /app/query_companion/
COPY rag_companion/ /app/rag_companion/
COPY utils/ /app/utils/

# Cloud Run mounts the bucket here at runtime.
RUN mkdir -p /mnt/gcs
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

EXPOSE 8080

ENTRYPOINT [ "/app/entrypoint.sh" ]
CMD ["sh", "-c", "exec adk web --host 0.0.0.0 --port ${PORT:-8080}"]
