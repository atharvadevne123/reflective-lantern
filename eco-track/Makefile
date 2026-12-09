.PHONY: install test lint format run docker-build docker-up clean retrain

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v --tb=short --cov=app --cov-report=term-missing

lint:
	python -m ruff check .
	python -m ruff format --check .

format:
	python -m ruff check . --fix
	python -m ruff format .

type-check:
	python -m mypy app/ --ignore-missing-imports

run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

retrain:
	python -c "from app.model import train_model; m = train_model(); print(m)"

generate-data:
	python scripts/generate_data.py -n 1000 -o /tmp/eco_track_data.csv

docker-build:
	docker build -t eco-track:latest .

docker-up:
	docker compose up --build

docker-down:
	docker compose down -v

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -f test_eco_track.db
