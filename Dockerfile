FROM python:3.11-slim AS deps
COPY requirements-cpu.txt /tmp/
RUN pip install --timeout 300 --no-cache-dir --prefix=/install -r /tmp/requirements-cpu.txt

FROM python:3.11-slim
COPY --from=deps /install /usr/local
WORKDIR /app
COPY model.py rollback.py script.py server.py experiments_results.csv ./
COPY Beauty/train.dat Beauty/test.dat ./Beauty/
COPY save_smoke/model/steam-1.pth ./save_smoke/model/
ENV OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
USER 10001
CMD ["python", "server.py"]
