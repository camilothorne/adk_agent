FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GOOGLE_GENAI_USE_VERTEXAI=TRUE \
    ADK_FORCE_LOCAL_STORAGE=1

# MONA is compiled by the CI workflow (see compile_and_test_gcp.yaml) and
# staged in build/mona/bin, so the image build does not need a compiler.
COPY build/mona/bin/mona /usr/local/bin/mona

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
