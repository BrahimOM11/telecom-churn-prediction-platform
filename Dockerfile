FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/
COPY data/ ./data/
RUN mkdir -p /app/models /app/data/reports /app/mlruns

# Génère le dataset, valide la qualité et entraîne un modèle initial si absent
RUN python src/generate_data.py \
    && python src/validate_data.py \
    && python src/train.py

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
