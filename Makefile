PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
RUFF ?= $(if $(wildcard .venv/bin/ruff),.venv/bin/ruff,ruff)
MYPY ?= $(if $(wildcard .venv/bin/mypy),.venv/bin/mypy,mypy)

.PHONY: check test lint typecheck demo chat research eval harness2-demo benchmark retrieval-benchmark model-smoke compare-models
check: test lint typecheck

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(RUFF) check agent tests
	$(RUFF) format --check agent tests

typecheck:
	$(MYPY) agent tests

AGENT_ENV_DIR ?= $(if $(wildcard $(HOME)/.env),$(HOME)/.env,)
MODEL ?=
WORKSPACE ?=

demo:
	@$(PYTHON) -m agent chat --demo

chat:
	@AGENT_ENV_DIR="$(AGENT_ENV_DIR)" $(PYTHON) -m agent chat $(if $(MODEL),--model "$(MODEL)",) $(if $(WORKSPACE),--workspace "$(WORKSPACE)",)

research:
	@AGENT_ENV_DIR="$(AGENT_ENV_DIR)" $(PYTHON) -m agent chat --profile agent/research.toml

eval:
	@PYTHONPATH=. $(PYTHON) tests/test_eval.py

harness2-demo:
	@$(PYTHON) -m agent probe --demo

benchmark:
	@PYTHONPATH=. $(PYTHON) tests/benchmark.py

retrieval-benchmark:
	@PYTHONPATH=. $(PYTHON) tests/test_retrieval.py

MODEL_PROFILE ?= agent/nvidia.toml
SECOND_PROFILE ?= agent/local.toml

model-smoke:
	@$(PYTHON) -m agent study --json --profile "$(MODEL_PROFILE)" --steps 1 --calls 0 --tokens 4096 'Ответь одним словом «Готово».'

compare-models:
	@$(PYTHON) -m agent study --json --compare-profiles --profile "$(MODEL_PROFILE)" --profile "$(SECOND_PROFILE)" --strategy direct --strategy vote --strategy roles --require фиолетовый --steps 23 --calls 0 --tokens 80000 'Ответь одним словом. Какой цвет получается при смешивании синей и красной краски?'
