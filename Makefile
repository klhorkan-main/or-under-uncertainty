.PHONY: test reproduce report posthoc
test:
	python -m pytest -q
reproduce: ## rerun every study on the held-out seeds, then rebuild the report
	python scripts/run.py all
	python scripts/report.py
posthoc: ## the tougher fleet baseline, added after the held-out run
	python scripts/posthoc.py
report:
	python scripts/report.py
