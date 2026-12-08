FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY inference/predict_core.py inference/api.py ./
RUN useradd -u 10001 -m appuser
USER appuser
ENV HTS_ARTIFACT_DIR=/models
EXPOSE 8000
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000"]
