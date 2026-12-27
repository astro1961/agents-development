PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
RUFF ?= $(if $(wildcard .venv/bin/ruff),.venv/bin/ruff,ruff)
MYPY ?= $(if $(wildcard .venv/bin/mypy),.venv/bin/mypy,mypy)

.PHONY: check test lint typecheck demo chat eval retrieval-benchmark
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

chat:
	@AGENT_ENV_DIR="$(AGENT_ENV_DIR)" $(PYTHON) -m agent chat $(if $(MODEL),--model "$(MODEL)",) $(if $(WORKSPACE),--workspace "$(WORKSPACE)",)

demo:
	@$(PYTHON) -m agent chat --demo

eval:
	@PYTHONPATH=. $(PYTHON) tests/test_eval.py

retrieval-benchmark:
	@PYTHONPATH=. $(PYTHON) tests/test_retrieval.py
