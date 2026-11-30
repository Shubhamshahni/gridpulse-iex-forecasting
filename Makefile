.PHONY: data sample baseline lint test all

data:
	python -m gridpulse.ingest.iex

sample:
	python -m gridpulse.ingest.iex --input data/sample/iex_sample.csv

baseline:
	python -m gridpulse.models.naive

lint:
	ruff check .

test:
	pytest

all: lint test sample