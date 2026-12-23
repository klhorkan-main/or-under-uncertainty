.PHONY: test reproduce report
test:
	python -m pytest -q
reproduce: ## rerun every study on the held-out seeds, then rebuild the report
	python scripts/run.py all
	python scripts/report.py
report:
	python scripts/report.py
