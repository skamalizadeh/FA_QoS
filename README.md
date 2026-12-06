# Exact-baseline benchmark of firefly algorithms for QoS-aware web service selection

Code, configuration, random seeds, instance definitions and raw results of the experiments in the manuscript.

## Data
Download QWS Dataset v2.0 from https://qwsdata.github.io and save the data file as `data/qws2.txt`
(its license does not permit redistribution, so the data are not included). Instances are defined by
random seeds and by QWS row indices (0-based position of the data row in `qws2.txt`), see below.

## Requirements
Python 3.10+, numpy, scipy, pandas, matplotlib, pillow (figures only).

## One-command reproduction
    python run_all.py                      # runs every step below in order, then writes comparison_report.txt
    python run_all.py --reuse-calibration  # same, but reuses the provided calibration.json
(The original results/ is copied to results_original/ first; a re-run after an interruption skips finished steps.)

## Reproduction (manual, in this order)
    mkdir -p results
    python calibrate.py                 # parameter calibration on separate instances -> results/calibration.json
    python run_multi.py                 # 12 scenarios x 20 instances x 5 algorithms x 5 runs   (about 15 min, 2 cores)
    gzip -k results/multi_runs.jsonl    # the analysis scripts read results/multi_runs.jsonl.gz
    python analyze_multi.py             # instance-level Friedman / Wilcoxon-Holm statistics
    python run_ablation_multi.py        # component ablation (about 30 min)
    python analyze_ablation.py
    python run_weights_multi.py         # 8 weight profiles x 4 scenarios x 10 instances (about 25 min)
    python analyze_weights.py
    python run_budget_multi.py          # 100,000-FE budget extension (about 11 min)
    python functional_groups.py         # functional groups of QWS services (prints member names for inspection)
    python run_functional.py            # functional groups versus random candidate sets (about 5 min)
    python analyze_budget_functional.py
    python make_paper_assets.py         # all numbers, tables and figures of the manuscript, FE-accounting test, solver timing
    python verify_exact.py              # exact solver versus exhaustive enumeration (380 small instances)
    python export_instances.py          # writes the instance definitions (already provided in results/)

All runs are deterministic given the seeds (see `inst_seed` in `run_multi.py` and the seeds in the other `run_*.py` files).
Wall-clock times depend on the machine.

## Files
- `qos_model.py`      QWS loader, instance generator, utility function, exact solver (throughput-threshold decomposition)
- `algorithms.py`     FA, DFA, PSO, GA, random search; every algorithm counts evaluations with one shared `Tracker`,
                      which checks the remaining budget before each evaluation (see Section 4.4 of the manuscript).
                      FA/DFA accept the options `accept` ("always"/"greedy") and DFA the option `absorb` (copy move on/off) for the ablation.
- `run_experiments.py`, `run_budget.py`, `run_ablation.py`, `analyze.py`   first-stage single-instance study (superseded; its outputs are in `results/legacy_single_instance/`); `run_experiments.py` still provides the shared constants and the calibration loader
- `results/fe_accounting_test.csv`   evaluation counter versus budget (20,000, 12,345 and 777 FEs) for all five algorithms
- `results/instance_candidates_main.csv.gz`, `results/instance_candidates_functional.csv.gz`   candidate sets of all 240 + 80 instances as QWS row indices, with seeds
- `results/functional_groups.csv`   functional groups as QWS row indices (`python functional_groups.py` prints the service names)
- `results/multi_runs.jsonl.gz`, `ablation_multi.jsonl`, `weights_multi.jsonl`, `budget_multi.jsonl`, `functional_runs.jsonl`   raw results of every run
- `results/multi_summary.csv`, `ablation_contrasts.csv`, `weights_cells.csv`, `budget_multi_summary.csv`, `functional_vs_random.csv`, `functional_paired_sensitivity.csv` (paired Wilcoxon sensitivity check), `paper_numbers.json`   derived statistics
