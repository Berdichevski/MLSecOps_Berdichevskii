FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV MODEL_PATH=/app/models/security_classifier.joblib

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY models ./models

RUN pip install --no-cache-dir -e .

EXPOSE 8000

CMD ["uvicorn", "security_classifier.api:app", "--host", "0.0.0.0", "--port", "8000"]
