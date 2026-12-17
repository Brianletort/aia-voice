FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir "fastapi>=0.115.0" "uvicorn[standard]>=0.30.0" "httpx>=0.27.0" "mcp>=1.6.0,<2.0.0"

COPY config /config
COPY services/homeassistant-mcp /app/
ENV PYTHONUNBUFFERED=1
ENV HA_ALIASES_FILE=/config/aliases.example.json
EXPOSE 8796
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8796"]
