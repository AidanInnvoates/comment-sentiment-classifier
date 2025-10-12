FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONPATH=/app
ENV RANDOM_SEED=42

CMD ["python", "-m", "src.train", "--data", "data/train.csv"]
