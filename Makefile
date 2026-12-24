PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: verify test test-ui
verify: test
	$(PYTHON) -B -m unittest tests.properties
	$(PYTHON) -m ruff format --check .
	$(PYTHON) -m ruff check .
	$(PYTHON) -m mypy autonomous_inference_lab
	$(PYTHON) -m mypy --strict $(addprefix autonomous_inference_lab/, \
		cli.py config.py decisions.py phases.py proposals.py overhead.py overhead_report.py \
		accounting.py environment.py failures.py history.py past_runs.py)
	git diff --check HEAD

test:
	$(PYTHON) -B -m unittest discover

test-ui:
	$(PYTHON) -B check_demo.py
