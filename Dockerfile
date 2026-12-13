# 1. Base Image: Slim Python 3.10
FROM python:3.10-slim

# 2. Set working directory
WORKDIR /app

# 3. Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 4. Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy Application Code
COPY app ./app

# Copy the frontend assets
COPY app/static ./app/static

# 6. Copy The RAG Artifacts (The Brain)
# We bake the index and metadata directly into the image
COPY faiss_index ./faiss_index
COPY metadata.json .

# 7. Expose the port
EXPOSE 80

# 8. Run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "80"]