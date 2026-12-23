PYTHON ?= python3
UV ?= uv
VENV ?= .venv
PRE_COMMIT := $(VENV)/bin/pre-commit
VENV_PYTHON := $(VENV)/bin/python
PYTHON_PATHS ?= .
DATASET_NAMES := $(sort $(foreach file,$(filter-out instructions/base.yaml,$(wildcard instructions/*_*.yaml)),$(firstword $(subst _, ,$(notdir $(file))))))

ifneq ($(filter $(firstword $(MAKECMDGOALS)),dataset train train-pause train-resume train-stop train-status train-logs train-export),)
ifneq ($(words $(MAKECMDGOALS)),3)
$(error Usage: make <dataset|train|train-pause|train-resume|train-stop|train-status|train-logs> <name> <lang>)
endif
DATASET_NAME := $(word 2,$(MAKECMDGOALS))
ifeq ($(filter $(DATASET_NAME),$(DATASET_NAMES)),)
$(error Unknown character: $(DATASET_NAME))
endif
DATASET_LANG := $(word 3,$(MAKECMDGOALS))
ifeq ($(filter $(DATASET_LANG),en es),)
$(error Unsupported language: $(DATASET_LANG); use en or es)
endif
DATASET_INSTRUCTIONS := instructions/$(DATASET_NAME)_$(DATASET_LANG).yaml
ifeq ($(wildcard $(DATASET_INSTRUCTIONS)),)
$(error No instructions found: $(DATASET_INSTRUCTIONS))
endif
.PHONY: dataset train train-pause train-resume train-stop train-status train-logs train-export $(DATASET_NAME) $(DATASET_LANG)
dataset:
	$(PYTHON) scripts/extract_lines.py $(DATASET_INSTRUCTIONS)
train train-pause train-resume train-stop train-status train-logs train-export:
	$(PYTHON) scripts/train.py $@ $(DATASET_INSTRUCTIONS)
$(DATASET_NAME) $(DATASET_LANG):
	@:
endif

.PHONY: all install setup lint format check test coverage typecheck clean update-hooks extract

all: check

install:
	UV_PROJECT_ENVIRONMENT="$(VENV)" $(UV) sync --python "$(PYTHON)"

setup: install
	"$(PRE_COMMIT)" install --install-hooks

lint:
	"$(PRE_COMMIT)" run --all-files

format:
	"$(PRE_COMMIT)" run --all-files --hook-stage manual

check: lint

extract:
	$(PYTHON) scripts/extract_lines.py $(INSTRUCTIONS)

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
