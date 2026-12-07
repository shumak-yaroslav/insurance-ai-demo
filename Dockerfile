FROM python:3.12-slim

# Tesseract reads scans and photos; fonts for rendering PDFs
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV HOST=0.0.0.0 \
    PORT=8000 \
    PYTHONUNBUFFERED=1 \
    DEMO_DB=/tmp/demo.sqlite3
EXPOSE 8000
CMD ["python", "run.py"]
