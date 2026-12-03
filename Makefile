# Reproduction targets for the paper. GNU make; every recipe is one documented command (see README.md).
#
#   make demo        installs nothing, runs the unit tests and the synthetic theory checks (no fingerprint images)
#   make all         every table, every figure and the paper audit, from the committed result bundles
#   make table_IV    one table of the paper: writes results/paper/table_IV.json
#   make fig_13      one figure of the paper: writes the file named in its caption under paper/figures/
#   make audit       osaudit: every number printed in paper/SCTC_paper.tex against results/paper/*.json
#   make evaluation  re-runs the preregistered evaluation (needs the FVC Set B images and MINDTCT; hours)
#
# The values cited by the paper are computed by scripts/paper_values.py and written through `osaudit run`, which
# records the command, the git commit and the sha256 of every input in the file. Commit before running it.

PYTHON  ?= python
OSAUDIT ?= osaudit

TABLES := table_I table_II table_III table_IV table_V table_VI table_VII
PARTS  := method protocol $(TABLES) results discussion
FIGURES := fig_1 fig_2 fig_3 fig_4 fig_5 fig_6 fig_7 fig_8 fig_9 fig_10 fig_11 fig_12 fig_13

# Inputs of each part of scripts/paper_values.py (recorded by osaudit with their sha256).
EVAL_IN   := --input results/evaluation/summary.json
IN_method    := --input sctc/config.py
IN_protocol  := $(EVAL_IN)
IN_table_I   := --input sctc/config.py
IN_table_II  := $(EVAL_IN)
IN_table_III := $(EVAL_IN)
IN_table_IV  := $(EVAL_IN)
IN_table_V   := --input results/design
IN_table_VI  := --input data/fvc_ongoing/fv_std_1_0.json
IN_table_VII := --input sctc/config.py
IN_results   := --input results/evaluation --input results/theory_checks.json --input results/fvc/parity.json
IN_discussion := $(EVAL_IN) --input data/fvc_ongoing/fv_std_1_0.json

.PHONY: all demo tables figures audit evaluation design theory notebook $(PARTS) $(FIGURES)

all: tables figures audit

demo:
	$(PYTHON) -m pytest tests -q
	$(PYTHON) experiments/theory_checks.py

tables: $(PARTS)

$(PARTS):
	$(OSAUDIT) run $(IN_$@) -o results/paper/$@.json -- $(PYTHON) scripts/paper_values.py $@

# Figures 1-12 come from the analysis notebook, which checks the SHA-256 digests of the result bundles first;
# Fig. 13 assembles the organizer's FV-STD-1.0 charts from data/fvc_ongoing/.
figures: notebook fig_13

notebook:
	$(PYTHON) tools/build_notebook.py

fig_1 fig_2 fig_3 fig_4 fig_5 fig_6 fig_7 fig_8 fig_9 fig_10 fig_11 fig_12: notebook

fig_13:
	$(PYTHON) scripts/fv_std_figure.py

osaudit.toml: scripts/make_osaudit_toml.py paper/SCTC_paper.tex
	$(PYTHON) scripts/make_osaudit_toml.py > osaudit.toml

audit:
	$(OSAUDIT)

evaluation:
	$(PYTHON) experiments/fvc_evaluation.py all

design:
	$(PYTHON) experiments/design_diagnostics.py d0 d9 d10 d1 d2 d5 d6 d12 baselines

theory:
	$(PYTHON) experiments/theory_checks.py
