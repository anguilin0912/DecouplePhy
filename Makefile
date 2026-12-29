PY ?= python3

.PHONY: all tables figures verify

all: tables figures verify

tables:
	$(PY) scripts/build_paper_tables.py
	$(PY) scripts/build_sensitivity_tables.py
	$(PY) scripts/build_repeat_summary.py

figures:
	$(PY) analysis/plot_main_performance.py
	$(PY) analysis/plot_ablation_study.py

verify:
	$(PY) scripts/verify_release.py
