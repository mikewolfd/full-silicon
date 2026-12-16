VENV ?= .venv
UV ?= uv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
PACKAGES ?= bge-small
SERVE_ARGS ?=
SETUP_ARGS ?=
NATIVE_PACKAGES := packages/fast-shared packages/fast-bge-small packages/fast-embeddinggemma-2 packages/fast-gemma4 packages/fast-pplx

.PHONY: build native clean serve setup uv-sync test-cpu test-cpu-pausable guard spill-guard leak-check worker-status hw-check

uv-sync:
	UV_PROJECT_ENVIRONMENT="$(VENV)" $(UV) sync --python 3.13 --extra dev

build:
	@set -e; \
	packages=$$($(PYTHON) -c 'from scripts.setup_all import parse_packages_arg; import sys; print(*parse_packages_arg(sys.argv[1]))' "$(PACKAGES)"); \
	set -- --package fast-worker; \
	for pkg in $$packages; do set -- "$$@" --package "fast-$$pkg"; done; \
	UV_PROJECT_ENVIRONMENT="$(VENV)" $(UV) sync --python 3.13 --inexact "$$@"
	"$(VENV)/bin/python" scripts/setup_all.py --packages "$(PACKAGES)" $(SETUP_ARGS)

setup:
	$(PYTHON) scripts/setup_all.py --packages "$(PACKAGES)" $(SETUP_ARGS)

native:
	@for pkg in $(NATIVE_PACKAGES); do \
		echo "==> Building native targets in $$pkg"; \
		$(MAKE) -C $$pkg PYTHON="$(abspath $(PYTHON))" native || exit 1; \
	done

clean:
	@for pkg in $(NATIVE_PACKAGES); do \
		$(MAKE) -C $$pkg clean; \
	done

serve:
	"$(VENV)/bin/full-silicon" serve $(SERVE_ARGS)

worker-status:
	$(PYTHON) -m fast_worker.cli status --why

hw-check:
	"$(VENV)/bin/full-silicon-hw-check"

test-cpu:
	$(PYTHON) -m pytest -q -m 'not gpu_ane' tests packages/fast-worker/tests packages/fast-agent/tests
	@set -e; for suite in packages/*/tests; do \
	  if ls "$$suite"/*_cpu.py >/dev/null 2>&1; then \
	    $(PYTHON) -m pytest -q -m 'not gpu_ane' "$$suite"/*_cpu.py; \
	  fi; \
	done

test-cpu-pausable:
	$(PYTHON) -m fast_worker.cli run --profile cpu --pausable --sync none --est-sec 900 --timeout-sec 2400 -- $(MAKE) test-cpu

guard:
	"$(VENV)/bin/fast-ir-guard" --strict-bool-mask --coreml packages/*/src packages/*/tests

spill-guard:
	$(PYTHON) -m fast_shared.spill_guard --workers 4

LEAK_PATTERN := /users/|\.gemini|antigravity|\.cache/archive-release|focus-macbook|~/work|~/desktop|~/documents|~/downloads|congress|docmeta|hhrg|crpt|senate|committee|appropriations|fused_v4|rosters_lookup
LEAK_PATHS := packages scripts tests docs pyproject.toml .agents LICENSE .gitignore README.md CHANGELOG.md
LEAK_HOME_PATTERN := ~/
LEAK_HOME_PATHS := docs README.md CHANGELOG.md pyproject.toml .agents LICENSE .gitignore
LEAK_REV ?=

leak-check:
	@$(PYTHON) scripts/leak_check.py $(if $(LEAK_REV),--rev $(LEAK_REV)) \
		--check '$(LEAK_PATTERN)' $(LEAK_PATHS) \
		--check '$(LEAK_HOME_PATTERN)' $(LEAK_HOME_PATHS)
