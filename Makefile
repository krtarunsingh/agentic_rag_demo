.PHONY: setup build run test format lint clean

PY=python

setup:
	$(PY) -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -r requirements.txt

build:
	$(PY) build_index.py --data_dir ./data/docs --storage_dir ./storage

run:
	$(PY) run.py --question "How does hybrid search + reranking improve RAG?" --max_loops 2

test:
	pytest

format:
	black . && isort .

clean:
	rm -rf storage traces .pytest_cache __pycache__ */__pycache__
