FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pipeline pipeline
COPY bench bench
COPY web web
# trained weights ship with the repo (3.4 MB); retrain with requirements-train.txt
COPY models models
# EPS is the simulated event rate for the single-container demo; free hosts get ~0.1 CPU
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 EPS=400 TICK=0.25
# On its own this serves the dashboard with the simulator and detector in-process.
# docker compose overrides the command per service for the full Kafka pipeline.
EXPOSE 7860
CMD ["sh", "-c", "uvicorn pipeline.gateway:app --host 0.0.0.0 --port ${PORT:-7860}"]
