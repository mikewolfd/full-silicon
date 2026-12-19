VENV ?= .venv
UV ?= uv
PYTHON ?= $(shell if [ -x '$(subst ','\'',$(VENV))/bin/python' ]; then printf '%s' '$(subst ','\'',$(VENV))/bin/python'; else printf '%s' python3; fi)
PACKAGES ?= bge-small
SERVE_ARGS ?=
SETUP_ARGS ?=
NATIVE_PACKAGES := packages/fast-shared packages/fast-bge-small packages/fast-embeddinggemma-2 packages/fast-gemma4 packages/fast-pplx

unexport PACKAGES

.PHONY: build native clean serve setup uv-sync test-cpu test-cpu-pausable guard leak-check worker-status hw-check

uv-sync:
	UV_PROJECT_ENVIRONMENT='$(subst ','\'',$(VENV))' '$(subst ','\'',$(UV))' sync --python 3.13 --extra dev

build:
	@set -e; \
	unset IFS; \
	raw_packages='$(subst ','\'',$(value PACKAGES))'; \
	case "$$raw_packages" in *[![:space:],]*) ;; *) echo "Specify PACKAGES or omit it for bge-small" >&2; exit 2 ;; esac; \
	packages=$$('$(subst ','\'',$(PYTHON))' -c 'import sys; sys.path.insert(0, "."); from scripts.setup_all import parse_packages_arg; print(*parse_packages_arg(sys.argv[1]))' "$$raw_packages"); \
	[ -n "$$packages" ]; \
	set -- fast-worker; \
	for pkg in $$packages; do set -- "$$@" "fast-$$pkg"; done; \
	for pkg in "$$@"; do \
		UV_PROJECT_ENVIRONMENT='$(subst ','\'',$(VENV))' '$(subst ','\'',$(UV))' sync --python 3.13 --inexact --package "$$pkg"; \
	done; \
	'$(subst ','\'',$(VENV))/bin/python' scripts/setup_all.py --packages "$$raw_packages" $(SETUP_ARGS)

setup:
	'$(subst ','\'',$(PYTHON))' scripts/setup_all.py --packages '$(subst ','\'',$(value PACKAGES))' $(SETUP_ARGS)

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
	'$(subst ','\'',$(VENV))/bin/full-silicon' serve $(SERVE_ARGS)

worker-status:
	'$(subst ','\'',$(PYTHON))' -m fast_worker.cli status --why

hw-check:
	'$(subst ','\'',$(VENV))/bin/full-silicon-hw-check'

test-cpu:
	'$(subst ','\'',$(PYTHON))' -m pytest -q -m 'not gpu_ane' tests packages/fast-worker/tests packages/fast-agent/tests
	@set -e; for suite in packages/*/tests; do \
	  if ls "$$suite"/*_cpu.py >/dev/null 2>&1; then \
	    '$(subst ','\'',$(PYTHON))' -m pytest -q -m 'not gpu_ane' "$$suite"/*_cpu.py; \
	  fi; \
	done

test-cpu-pausable:
	'$(subst ','\'',$(PYTHON))' -m fast_worker.cli run --profile cpu --pausable --sync none --est-sec 900 --timeout-sec 2400 -- $(MAKE) test-cpu

guard:
	'$(subst ','\'',$(VENV))/bin/fast-ir-guard' --strict-bool-mask --coreml packages/*/src packages/*/tests

LEAK_PATTERN := /users/|\.gemini|antigravity|\.cache/archive-release|focus-macbook|~/work|~/desktop|~/documents|~/downloads|congress|docmeta|hhrg|crpt|senate|committee|appropriations|fused_v4|rosters_lookup
LEAK_PATHS := .github packages scripts tests docs configs pyproject.toml LICENSE .gitignore README.md
LEAK_HOME_PATTERN := ~/
LEAK_HOME_PATHS := docs configs README.md pyproject.toml LICENSE .gitignore
LEAK_REV ?=

leak-check:
	@'$(subst ','\'',$(PYTHON))' scripts/leak_check.py $(if $(LEAK_REV),--rev $(LEAK_REV)) \
		--check '$(LEAK_PATTERN)' $(LEAK_PATHS) \
		--check '$(LEAK_HOME_PATTERN)' $(LEAK_HOME_PATHS)
