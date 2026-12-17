FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir "fastapi>=0.115.0" "uvicorn[standard]>=0.30.0" "mcp>=1.6.0,<2.0.0"

COPY services/host-actions-mcp /app/
ENV PYTHONUNBUFFERED=1
ENV HOST_NOTES_DIR=/notes
EXPOSE 8798
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8798"]
