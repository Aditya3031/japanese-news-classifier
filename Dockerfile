FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml .
COPY src/ src/
COPY artifacts/model.joblib artifacts/model.joblib
RUN pip install --no-cache-dir --no-deps .
ENV JNC_MODEL_PATH=/app/artifacts/model.joblib
EXPOSE 8000
CMD ["uvicorn", "jnc.api:app", "--host", "0.0.0.0", "--port", "8000"]
