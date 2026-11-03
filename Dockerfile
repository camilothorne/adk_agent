FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GOOGLE_GENAI_USE_VERTEXAI=TRUE \
    DATA_PATH=/app/query_companion/.adk

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY query_companion/ /app/query_companion/
COPY utils/ /app/utils/

# Ensure data directory exists for GCS mount
RUN mkdir -p /mnt/gcs
RUN ln -s /mnt/gcs/adk-state /app/query_companion/.adk # set up before deployment!!!
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

EXPOSE 8080

CMD ["sh", "-c", "exec adk web --host 0.0.0.0 --port ${PORT:-8080}"]