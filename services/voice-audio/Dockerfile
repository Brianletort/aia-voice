FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng libsndfile1 ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY services/voice-audio/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY services/voice-audio/ /app/
ENV PYTHONUNBUFFERED=1
EXPOSE 8094
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8094"]
