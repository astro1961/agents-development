PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
RUFF ?= $(if $(wildcard .venv/bin/ruff),.venv/bin/ruff,ruff)
MYPY ?= $(if $(wildcard .venv/bin/mypy),.venv/bin/mypy,mypy)

.PHONY: check test lint typecheck demo chat eval live-eval retrieval-benchmark context-benchmark local-check
check: test lint typecheck

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(RUFF) check agent tests evals
	$(RUFF) format --check agent tests evals

typecheck:
	$(MYPY) agent tests evals

AGENT_ENV_DIR ?= $(if $(wildcard $(HOME)/.env),$(HOME)/.env,)
MODEL ?=
WORKSPACE ?=

chat:
	@AGENT_ENV_DIR="$(AGENT_ENV_DIR)" $(PYTHON) -m agent chat $(if $(MODEL),--model "$(MODEL)",) $(if $(WORKSPACE),--workspace "$(WORKSPACE)",)

demo:
	@$(PYTHON) -m agent chat --demo

eval:
	@PYTHONPATH=. $(PYTHON) tests/test_eval.py

live-eval:
	@AGENT_ENV_DIR="$(AGENT_ENV_DIR)" PYTHONPATH=. $(PYTHON) evals/live_eval.py $(if $(MODEL),--model "$(MODEL)",)

local-check:
	@$(PYTHON) -m agent --model local --json '/local'
	@$(PYTHON) -m evals.tool_eval --model local

context-benchmark:
	@$(PYTHON) -m evals.live_eval --scenario context --offline $(if $(MODEL),--model "$(MODEL)",)

retrieval-benchmark:
	@PYTHONPATH=. $(PYTHON) tests/test_retrieval.py
