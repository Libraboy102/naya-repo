# Minimal Dockerfile for FastAPI + Uvicorn (CPU)
FROM python:3.11-slim

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Workdir
WORKDIR /app

# Copy files
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

# Expose port (Render/Railway/Vercel will map)
ENV PORT=7860
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT}
