# Common tasks. Run `make help` for a list.
PROCS ?= 4
SEEDS ?= 0 1
STEPS ?= 4000000
# e.g. make install PYTHON=python3.11
PYTHON ?= python3
# set BIN= to use tools already on PATH instead of .venv/
BIN ?= .venv/bin/

.PHONY: help install install-uv test lint format traces validate train run quick figures demo all docker clean

help:            ## show this help
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install:         ## create .venv and install with RL + dev extras
	$(PYTHON) -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
	.venv/bin/pip install -e ".[rl,dev]"

install-uv:      ## same, without sudo: uv downloads its own Python 3.12
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
	uv pip install --python .venv/bin/python -e ".[rl,dev]"

test:            ## run the test suite (fast tests only)
	$(BIN)pytest -m "not slow"

lint:            ## ruff lint + format check
	$(BIN)ruff check src tests && $(BIN)ruff format --check src tests

format:          ## auto-format
	$(BIN)ruff check --fix src tests && $(BIN)ruff format src tests

traces:          ## download Mahimahi LTE traces
	scripts/get_traces.sh

validate:        ## E0: textbook checks for Reno / CUBIC / Vegas / BBR
	$(BIN)ccsim validate

train:           ## train Aurora for each seed in SEEDS (30-60 min per seed on one core)
	@for s in $(SEEDS); do $(BIN)ccsim train --steps $(STEPS) --seed $$s; done

run:             ## run experiments E1-E5
	$(BIN)ccsim run --procs $(PROCS)

quick:           ## quick version of all experiments (about one minute)
	$(BIN)ccsim run --quick --procs $(PROCS) && $(BIN)ccsim figures

figures:         ## figures + results/summary.json
	$(BIN)ccsim figures

demo:            ## regenerate demo/data.js from the seed-0 policy
	$(BIN)ccsim demo --policy models/aurora_s0_policy.json

all: traces validate run figures   ## everything except training (uses the policies in models/)

docker:          ## build the Docker image
	docker build -t ccsim .

clean:           ## remove generated results and figures
	rm -rf results/*.json figures/*.png
