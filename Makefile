PYTHON ?= python3
VENV ?= .venv
PRE_COMMIT := $(VENV)/bin/pre-commit
VENV_PYTHON := $(VENV)/bin/python
PYTHON_PATHS ?= .

.PHONY: all install setup lint format check test coverage typecheck clean update-hooks

all: check

install:
	$(PYTHON) -m venv "$(VENV)"
	"$(VENV_PYTHON)" -m pip install -r requirements-dev.txt

setup: install
	"$(PRE_COMMIT)" install --install-hooks

lint:
	"$(PRE_COMMIT)" run --all-files

format:
	"$(PRE_COMMIT)" run --all-files --hook-stage manual

check: lint

spellcheck:
	"$(PRE_COMMIT)" run cspell --all-files

test:
	"$(VENV_PYTHON)" -m pytest -m "not slow and not gpu and not training and not integration"

coverage:
	"$(VENV_PYTHON)" -m pytest --cov=. --cov-report=term-missing -m "not slow and not gpu and not training and not integration"

typecheck:
	"$(VENV_PYTHON)" -m mypy --config-file pyproject.toml $(PYTHON_PATHS)

update-hooks:
	"$(PRE_COMMIT)" autoupdate

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov
	rm -f .coverage coverage.xml
