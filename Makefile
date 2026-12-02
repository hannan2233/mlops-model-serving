.PHONY: data train evaluate test serve docker-up docker-down

data:
	python -m src.generate_data

train:
	python -m src.train

evaluate:
	python -m src.evaluate

test:
	pytest -q

serve:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
