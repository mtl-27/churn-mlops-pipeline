
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

# Allow slower package downloads and retry network failures.
RUN python -m pip install \
    --no-cache-dir \
    --timeout 180 \
    --retries 10 \
    -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
