PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
RUFF ?= $(if $(wildcard .venv/bin/ruff),.venv/bin/ruff,ruff)
MYPY ?= $(if $(wildcard .venv/bin/mypy),.venv/bin/mypy,mypy)

.PHONY: check test lint typecheck demo analyst research eval harness2-demo brief benchmark retrieval-benchmark
check: test lint typecheck

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(RUFF) check agent tests
	$(RUFF) format --check agent tests

typecheck:
	$(MYPY) agent tests

demo:
	@$(PYTHON) -m agent chat --demo

analyst:
	@$(PYTHON) -m agent chat --profile agent/marketplace-nvidia.toml

research:
	@$(PYTHON) -m agent chat --profile agent/research.toml

eval:
	@PYTHONPATH=. $(PYTHON) tests/test_eval.py

harness2-demo:
	@$(PYTHON) -m agent probe --demo

brief:
	@$(PYTHON) -m agent.marketplace.brief

benchmark:
	@PYTHONPATH=. $(PYTHON) tests/benchmark.py

retrieval-benchmark:
	@PYTHONPATH=. $(PYTHON) tests/test_retrieval.py
