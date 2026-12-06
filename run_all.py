"""Run the whole pipeline in the correct order and compare the new results with the originals.

Usage (from inside this folder, with data/qws2.txt in place):
    python run_all.py                      # full run (about 1.5-2 h on 2 cores)
    python run_all.py --reuse-calibration  # skip calibrate.py and reuse the original calibration.json
    python run_all.py --compare-only       # only compare results/ with results_original/
    python run_all.py --force              # ignore the 'done' markers and run every step again

What it does:
 1. checks data/qws2.txt
 2. copies the current results/ to results_original/ (only if that folder does not exist yet)
 3. starts with an empty results/ (the run_*.py scripts append, so stale files would corrupt a new run)
 4. runs every step, logs to run_all_log.txt, stops at the first error; a re-run skips finished steps
 5. writes comparison_report.txt (new results versus results_original; timing columns are ignored)
"""
import argparse, gzip, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
RES, ORIG, DONE, LOG = Path("results"), Path("results_original"), Path("results/.done_steps"), Path("run_all_log.txt")
PY = sys.executable

STEPS = [  # (name, command, approx. minutes)
    ("calibrate", ["calibrate.py"], 20),
    ("run_multi", ["run_multi.py"], 15),
    ("gzip_multi", None, 0),                      # handled in Python
    ("analyze_multi", ["analyze_multi.py"], 1),
    ("run_ablation_multi", ["run_ablation_multi.py"], 30),
    ("analyze_ablation", ["analyze_ablation.py"], 1),
    ("run_weights_multi", ["run_weights_multi.py"], 25),
    ("analyze_weights", ["analyze_weights.py"], 1),
    ("run_budget_multi", ["run_budget_multi.py"], 11),
    ("functional_groups", ["functional_groups.py"], 1),
    ("run_functional", ["run_functional.py"], 5),
    ("analyze_budget_functional", ["analyze_budget_functional.py"], 1),
    ("make_paper_assets", ["make_paper_assets.py"], 5),
    ("verify_exact", ["verify_exact.py"], 5),
]

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh: fh.write(line + "\n")

def done_steps():
    return set(DONE.read_text().split()) if DONE.exists() else set()

def mark(name):
    with open(DONE, "a") as fh: fh.write(name + "\n")

def gzip_multi():
    src, dst = RES / "multi_runs.jsonl", RES / "multi_runs.jsonl.gz"
    with open(src, "rb") as f, gzip.open(dst, "wb") as g: shutil.copyfileobj(f, g)

def run_pipeline(reuse_cal, force):
    if not Path("data/qws2.txt").exists():
        sys.exit("data/qws2.txt not found. Download QWS 2.0 from https://qwsdata.github.io and save it there.")
    if not ORIG.exists():
        if RES.exists(): shutil.copytree(RES, ORIG); log(f"backup of results/ -> {ORIG}/")
        else: sys.exit("results/ not found, nothing to compare with. Put the original results/ folder here first.")
    if force or not DONE.exists():
        if RES.exists(): shutil.rmtree(RES)   # fresh start (the original is safe in results_original/)
    RES.mkdir(exist_ok=True)
    if reuse_cal and not (RES / "calibration.json").exists():
        shutil.copy(ORIG / "calibration.json", RES / "calibration.json"); mark("calibrate"); log("reusing original calibration.json")
    finished = done_steps(); t_all = time.time()
    for i, (name, cmd, mins) in enumerate(STEPS, 1):
        if name in finished: log(f"[{i}/{len(STEPS)}] {name}: already done, skipped"); continue
        log(f"[{i}/{len(STEPS)}] {name} (about {mins} min) ...")
        t0 = time.time()
        if cmd is None: gzip_multi()
        else:
            with open(LOG, "a", encoding="utf-8") as fh:
                rc = subprocess.run([PY] + cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
            if rc != 0: sys.exit(f"Step {name} failed (exit code {rc}). See {LOG}. Fix the problem and run again; finished steps are skipped.")
        mark(name); log(f"    done in {(time.time() - t0) / 60:.1f} min")
    log(f"all steps finished in {(time.time() - t_all) / 60:.1f} min")

# ------------------------------------------------------------------ comparison
IGNORE = ("time", "runtime", "ms", "wall", "fe_to_1pct_median_time")

def flat(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items(): yield from flat(v, f"{prefix}{k}.")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj): yield from flat(v, f"{prefix}{i}.")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool): yield prefix.rstrip("."), float(obj)

def compare_json(a, b):
    A, B = dict(flat(json.load(open(a)))), dict(flat(json.load(open(b))))
    keys = [k for k in A if k in B and not any(t in k.lower() for t in IGNORE)]
    diffs = [(k, abs(A[k] - B[k])) for k in keys if not (math.isnan(A[k]) and math.isnan(B[k]))]
    return len(keys), (max(d for _, d in diffs) if diffs else 0.0), [k for k, d in diffs if d > 1e-6][:5]

def compare_csv(a, b):
    import pandas as pd, numpy as np
    A, B = pd.read_csv(a), pd.read_csv(b)
    if A.shape != B.shape: return None, f"shape {A.shape} vs {B.shape}", []
    cols = [c for c in A.columns if c in B.columns and not any(t in c.lower() for t in IGNORE)
            and pd.api.types.is_numeric_dtype(A[c]) and pd.api.types.is_numeric_dtype(B[c])]
    worst = 0.0; bad = []
    for c in cols:
        d = np.nanmax(np.abs(A[c].to_numpy(float) - B[c].to_numpy(float))) if len(A) else 0.0
        worst = max(worst, d)
        if d > 1e-6: bad.append(c)
    return len(cols), worst, bad[:5]

def compare():
    if not (ORIG.exists() and RES.exists()): sys.exit("Need both results/ and results_original/.")
    lines = ["Comparison of results/ (new run) with results_original/ (timing columns ignored)",
             "OK = max absolute difference <= 1e-6; small differences (1e-6 .. 1e-3) can come from other NumPy/SciPy versions;",
             "larger differences usually mean a different QWS file, a different calibration.json or a different code version.", ""]
    files = ["paper_numbers.json", "multi_stats.json", "multi_summary.csv", "multi_instance_gaps.csv", "paper_table3.csv",
             "ablation_contrasts.csv", "ablation_instance_gaps.csv", "weights_cells.csv", "weights_dfa_vs_ga.csv",
             "budget_multi_summary.csv", "functional_vs_random.csv", "functional_paired_sensitivity.csv", "calibration.json"]
    n_bad = 0
    for f in files:
        a, b = ORIG / f, RES / f
        if not b.exists(): lines.append(f"MISSING in new results : {f}"); n_bad += 1; continue
        if not a.exists(): lines.append(f"not in original (new only): {f}"); continue
        try:
            if f.endswith(".json"):
                n, worst, bad = compare_json(a, b)
            else:
                n, worst, bad = compare_csv(a, b)
        except Exception as e:
            lines.append(f"ERROR comparing {f}: {e}"); n_bad += 1; continue
        if n is None: lines.append(f"DIFFERENT SHAPE        : {f}: {worst}"); n_bad += 1; continue
        ok = isinstance(worst, float) and worst <= 1e-6
        n_bad += 0 if ok else 1
        lines.append(f"{'OK       ' if ok else 'DIFFERENT'}  {f:38s} max|diff| = {worst:.3g}" + ("" if ok else f"   (columns/keys: {bad})"))
    lines += ["", "OVERALL: " + ("all compared files match the original results." if n_bad == 0 else f"{n_bad} file(s) differ; see above.")]
    txt = "\n".join(lines); Path("comparison_report.txt").write_text(txt, encoding="utf-8"); print("\n" + txt)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reuse-calibration", action="store_true", help="skip calibrate.py and reuse the original calibration.json")
    ap.add_argument("--compare-only", action="store_true", help="only compare results/ with results_original/")
    ap.add_argument("--force", action="store_true", help="ignore done-markers and rerun everything from scratch")
    a = ap.parse_args()
    if not a.compare_only: run_pipeline(a.reuse_calibration, a.force)
    compare()
