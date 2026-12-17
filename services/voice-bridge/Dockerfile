FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir \
    "fastapi>=0.115.0" "uvicorn[standard]>=0.30.0" "httpx>=0.27.0" \
    "numpy>=1.26.0" "onnxruntime>=1.18.0" "websockets>=12.0"

COPY services/voice-bridge /app/
ENV PYTHONUNBUFFERED=1
EXPOSE 8795
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8795"]
