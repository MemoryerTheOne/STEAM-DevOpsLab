# Stage 1: Build Angular frontend
FROM node:20-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: CPU PyTorch backend + PHP portal + built Angular frontend
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install PHP CLI (for the PHP experiment portal) alongside system certs
RUN apt-get update && \
    apt-get install -y --no-install-recommends php-cli && \
    rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch and project dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir numpy tqdm

# Copy project source, datasets, lite checkpoint, PHP portal, and built frontend
COPY . /app
COPY --from=frontend-builder /frontend/dist/steam-dashboard/browser /app/frontend_dist
RUN sed -i 's/\r$//' /app/entrypoint.sh && chmod +x /app/entrypoint.sh

EXPOSE 8080 8081

# Default command runs Python Core i7 --lite backend + Angular (:8080) and PHP portal (:8081)
CMD ["/app/entrypoint.sh"]
