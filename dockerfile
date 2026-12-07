FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

RUN python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"

COPY . .
WORKDIR /app/src/rag_app_demo
ENV LANCEDB_URI=/data/lancedb IMAGE_DIR=/data/images HF_HOME=/data/hf
CMD streamlit run frontend.py --server.port=${PORT:-8501} --server.address=0.0.0.0