FROM python:3.12.11-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --disable-pip-version-check --no-cache-dir -r requirements.txt
COPY data/ data/
COPY src/ ./
COPY tools/client.py tools/evaluate.py tools/test_all.py ./
COPY tools/validate_data.py tools/
