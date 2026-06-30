SHELL := /bin/bash
export PATH := $(HOME)/.local/bin:$(HOME)/.cargo/bin:$(PATH)

.PHONY: setup fetch cache models track run eval test clean

setup:
	uv sync --extra dev
	@echo ""
	@echo "✓ Dependencies installed."
	@echo "  Copy .env.example → .env and set ANTHROPIC_API_KEY (optional but recommended)."
	@echo "  Then: make fetch && make run"

fetch:
	@if [ ! -f .env ]; then cp .env.example .env; fi
	uv run python -m app.ingest.downloader
	@echo "✓ Clip downloaded and media extracted. Next: make cache"

cache:
	@if [ ! -f .env ]; then cp .env.example .env; fi
	uv run python -m app.precompute
	@echo "✓ Timeline cached. Demos now run video-synced with zero token usage: make run"

models:
	uv run --python 3.12 --with "ultralytics>=8.3" --with "onnx>=1.16" python scripts/export_models.py
	@echo "✓ ONNX models exported to ./models/. Next: make track"

track:
	uv run python -m app.tracking.precompute
	@echo "✓ Player tracking cached → data/cache/tracks.json. Run: make run"

defense:
	uv run python -m app.defense.precompute
	@echo "✓ Defensive analytics cached → data/cache/defense.json. Run: make run"

run:
	@if [ ! -f .env ]; then cp .env.example .env; fi
	uv run uvicorn app.server:app --host 0.0.0.0 --port 8000 --reload

eval:
	uv run python -m app.eval.evaluator

test:
	uv run pytest tests/ -v

clean:
	rm -rf data/__pycache__ app/__pycache__
	find . -name "*.pyc" -delete
