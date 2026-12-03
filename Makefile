PY ?= python3
VENV ?= .venv
VENV_PY := $(VENV)/bin/python
WORKERS ?= 4
CALLS ?= 5000
export PYTHONPATH := src
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: help run demo test train bench docker-build docker-run clean

help: ## show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

run: demo ## one-command end-to-end run on sample evaluation data

demo: ## generate 5,000 adversarial calls, audit, verify, benchmark and report
	$(PY) -m aegis demo --calls $(CALLS) --workers $(WORKERS) --out out

$(VENV_PY): requirements-dev.txt
	$(PY) -m venv $(VENV)
	$(VENV_PY) -m pip install --disable-pip-version-check -r requirements-dev.txt

test: $(VENV_PY) ## run the full unit, property, invariant and concurrency suite
	$(VENV_PY) -m pytest

train: ## regenerate the pinned calibration model from training seeds
	$(PY) -m aegis generate --calls 6000 --split train --seed 101 --out data/train.jsonl --labels data/train.labels.jsonl
	$(PY) -m aegis generate --calls 2000 --split calibration --seed 202 --out data/calibration.jsonl --labels data/calibration.labels.jsonl
	$(PY) -m aegis train --train-calls data/train.jsonl --train-labels data/train.labels.jsonl \
		--cal-calls data/calibration.jsonl --cal-labels data/calibration.labels.jsonl \
		--out models/model.json
	$(PY) -c "import json;m=json.load(open('models/model.json'));print('model',m['sha256'][:16],'threshold',m['threshold'])"

bench: ## 20k-call throughput + worker-count determinism proof
	$(PY) -m aegis bench --calls 20000 --workers $(WORKERS) --out out

docker-build: ## build the pinned production image
	docker build -t aegis-voice-safety:1.0.0 .

docker-run: docker-build ## audit 5,000 sample calls in the container
	docker run --rm -v "$$(pwd)/out:/app/out" aegis-voice-safety:1.0.0

clean: ## remove generated artifacts (model is committed and preserved)
	rm -rf out data .pytest_cache .hypothesis
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
