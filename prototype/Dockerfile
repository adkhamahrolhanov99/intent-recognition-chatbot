FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY app.py .
COPY templates.py .
COPY database.py .
COPY index.html .
COPY twitter_onnx_int8/ ./twitter_onnx_int8/

# HuggingFace Spaces non-root user
RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

# Persistent volume for DB
ENV DB_PATH=/app/data/conversations.db
RUN mkdir -p /app/data

ENV MODEL_DIR=/app/twitter_onnx_int8
EXPOSE 7860

CMD ["python", "app.py"]
