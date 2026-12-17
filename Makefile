SRC = simple_decoder
EXE = $(SRC)

VENV = .venv
PYTHON = $(VENV)/bin/python

HF_CACHE = .hf_cache
HF_CACHE_DIR = $(CURDIR)/$(HF_CACHE)

HF_SETUP = HF_HOME="$(HF_CACHE_DIR)" HUGGINGFACE_HUB_CACHE="$(HF_CACHE_DIR)/hub" TRANSFORMERS_CACHE="$(HF_CACHE_DIR)/transformers"


TRASH = $(SRC)/__pycache__ $(SRC)/llm_sdk/__pycache__ __pycache__ $(VENV) .mypy_cache .pytest_cache data/output

MYPY_FLAGS = --strict --no-error-summary

# ANSI codes
GREEN = \033[0;32m
RED = \033[0;31m
YELLOW = \033[0;33m
BOLD = \033[1m

SUCCESS = \033[1;92m
RESET = \033[0m

.PHONY: install run run-interactive test lint debug clean cache_clean

install:
	@uv sync

run:
	@$(HF_SETUP) uv run python -m $(EXE) $(FLAGS)

run-interactive:
	@$(HF_SETUP) uv run python -m $(EXE) --interactive $(FLAGS)

test:
	@uv run pytest

lint:
	@echo "$(BOLD)Verifying project source code:$(RESET)"

	@echo "$(YELLOW)Running flake8...$(RESET)"
	@$(PYTHON) -m flake8 $(SRC) tests
	@echo "$(GREEN)No formatting errors found$(RESET)"

	@echo "\n$(YELLOW)Running mypy...$(RESET)"
	@$(PYTHON) -m mypy $(SRC) tests $(MYPY_FLAGS)
	@echo "$(GREEN)No typing errors found$(RESET)"

	@echo "\n$(SUCCESS)Success: no errors found in source code!$(RESET)"

debug:
	@$(HF_SETUP) $(PYTHON) -m pdb -m $(EXE) $(FLAGS)

clean:
	@echo "$(YELLOW)Initiating cleanup operation...$(RESET)"
	@found=0; \
	for i in $(TRASH); do \
		if [ -d "$$i" ]; then \
			echo " - Removed directory $(RED)'$$i'$(RESET)"; \
			found=1; \
		elif [ -f "$$i" ]; then \
			echo " - Removed file $(RED)'$$i'$(RESET)"; \
			found=1; \
		fi; \
	done; \
	if [ $$found -eq 0 ]; then \
		echo "$(GREEN)Nothing to clean :)$(RESET)"; \
	fi
	@rm -rf $(TRASH)
	@echo "$(SUCCESS)\nCleanup complete!$(RESET)"

cache_clean:
	@echo "$(YELLOW)Initiating cache cleanup operation...$(RESET)"
	@echo "Deleting $(RED)$(HF_CACHE)$(RESET)"
	@rm -rf $(HF_CACHE_DIR)
	@echo "$(SUCCESS)\nCache cleanup complete!$(RESET)"