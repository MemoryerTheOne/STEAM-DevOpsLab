FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install CPU-only PyTorch and project dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir numpy tqdm

# Copy project source, datasets, and checkpoints
COPY . /app

# Default command runs the unit test suite; override to run main.py / evaluate_on_mod.py
CMD ["python", "-m", "unittest", "discover", "-s", "tests", "-v"]
