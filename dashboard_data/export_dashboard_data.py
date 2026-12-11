"""Export the saved eval and benchmark results to CSVs for a BI dashboard.

Reads only files already in the repo; does not call Ollama and does not modify
any source file.

  * eval_results.csv  <- evals/cases.py (all 47 cases) + the Failures table of
    evals/results_ollama_llama3.2.md. Every case not listed as a failure passed,
    so predicted_tool = expected_tool for it. The eval does not time requests,
    so latency_ms is left empty.
  * latency_runs.csv  <- benchmarks/results_ollama.csv (raw per-run data). One
    row per run per design, using the same columns the benchmark summary uses:
    naive = `full` (sentence runs), sentence_streaming = `first_chunk`
    (sentence runs), clause_streaming = `first_chunk` (clause runs).

Usage:  python dashboard_data/export_dashboard_data.py
"""
import csv
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "dashboard_data")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "evals"))

from cases import MULTI_TURN_CASES, SINGLE_TURN_CASES  # noqa: E402

EVAL_MD = os.path.join(ROOT, "evals", "results_ollama_llama3.2.md")
BENCH_CSV = os.path.join(ROOT, "benchmarks", "results_ollama.csv")


def read_failures(path):
    """{(suite, case_name): predicted} from the report's Failures table."""
    failures, in_table = {}, False
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("## Failures"):
                in_table = True
                continue
            if in_table and line.startswith("| ") and not line.startswith("| Suite"):
                suite, name, _expected, predicted = [c.strip() for c in line.strip().strip("|").split("|")]
                failures[(suite, name)] = predicted
    return failures


def export_eval():
    failures = read_failures(EVAL_MD)
    jobs = [("single", p, p, e) for p, e in SINGLE_TURN_CASES]
    jobs += [("multi", c.name, f"{c.name}: ...{c.user}", c.expected) for c in MULTI_TURN_CASES]
    rows, matched = [], 0
    for i, (suite, case_id, report_name, expected) in enumerate(jobs, 1):
        predicted = failures.get((suite, report_name), expected)
        matched += (suite, report_name) in failures
        rows.append({"case_id": f"{suite[0].upper()}{i:02d}", "case_text": case_id,
                     "turn_type": suite, "expected_tool": expected,
                     "predicted_tool": predicted, "correct": str(predicted == expected).lower(),
                     "latency_ms": ""})
    assert matched == len(failures), f"only {matched}/{len(failures)} failures matched a case"
    with open(os.path.join(OUT, "eval_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def export_latency():
    with open(BENCH_CSV, encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    rows = []
    for idx, r in enumerate(runs, 1):
        if r["mode"] == "sentence":
            designs = [("naive_full_reply", r["full"]), ("sentence_streaming", r["first_chunk"])]
        else:
            designs = [("clause_streaming", r["first_chunk"])]
        for design, value in designs:
            rows.append({"run_id": f"{r['set']}-{idx:02d}-{r['mode']}-rep{r['rep']}",
                         "prompt": r["prompt"], "design": design,
                         "metric": "time_to_first_chunk",
                         "value_seconds": f"{float(value):.3f}",
                         "tool_called": r["tools"]})
    with open(os.path.join(OUT, "latency_runs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    ev = export_eval()
    lat = export_latency()
    print(f"eval_results.csv: {len(ev)} rows, {sum(r['correct'] == 'true' for r in ev)} correct")
    print(f"latency_runs.csv: {len(lat)} rows")
    print("confusion:", sorted(Counter((r["expected_tool"], r["predicted_tool"]) for r in ev).items()))
