PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: verify test test-ui
verify: test
	$(PYTHON) -B -m unittest tests.properties
	$(PYTHON) -m ruff check .
	$(PYTHON) -m mypy autonomous_inference_lab
	$(PYTHON) -m mypy --strict autonomous_inference_lab/config.py autonomous_inference_lab/decisions.py autonomous_inference_lab/overhead.py autonomous_inference_lab/overhead_report.py
	git diff --check HEAD

test:
	$(PYTHON) -B -m unittest discover

test-ui:
	$(PYTHON) -B check_demo.py
