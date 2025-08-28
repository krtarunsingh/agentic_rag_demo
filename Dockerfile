FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -U pip && pip install --no-cache-dir -r requirements.txt

COPY . /app

# Default: build index then run a sample question
CMD ["/bin/bash","-lc","python build_index.py --data_dir ./data/docs --storage_dir ./storage && python run.py --question 'How does hybrid search + reranking improve RAG?' --max_loops 2"]
