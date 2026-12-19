"""Reproduce the within-developer analysis of the 2026 Stack Overflow survey."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SURVEY = ROOT / "data" / "survey_results_public.csv"
RESULTS = ROOT / "results"
OUTPUT = ROOT / "output"
CHECKSUM = "ad520b4d5d71f240141e63f0d6f81a3b1898cbdc69efe9ea985496533b15fc2c"


def check_sample():
    from sample_counts import count_responses, verify

    if not SURVEY.is_file():
        raise FileNotFoundError(
            "Place survey_results_public.csv in data/ as described in README.md."
        )
    with SURVEY.open("rb") as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != CHECKSUM:
            raise ValueError(
                "Survey checksum mismatch. Use the unmodified CSV specified in README.md."
            )
    with SURVEY.open(encoding="utf-8-sig", newline="") as source:
        summary = count_responses(source)
    verify(summary)
    return summary


def analyze():
    from contrasts import estimate_contrasts
    from inference import estimate_inference
    from models import fit_models
    from patterns import examine_patterns
    from task_comparisons import compare_tasks

    main = OUTPUT / "main"
    contrasts = OUTPUT / "contrasts"
    for folder in (main, contrasts):
        folder.mkdir(parents=True, exist_ok=True)
    design = fit_models(SURVEY, main)
    estimate_contrasts(design, contrasts)
    estimate_inference(design, main, contrasts)
    compare_tasks(design, contrasts)
    examine_patterns(design, contrasts)
    print("Primary estimates: output/main/primary_contrasts.csv")


def render(results):
    from figures import draw_figures
    from tables import make_tables

    figures = OUTPUT / "figures"
    tables = OUTPUT / "tables"
    for folder in (figures, tables):
        folder.mkdir(parents=True, exist_ok=True)
    draw_figures(results, figures)
    make_tables(results, tables)
    print("Figures and LaTeX files: output/figures/ and output/tables/")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--check-only", action="store_true", help="Verify the input and sample counts."
    )
    modes.add_argument(
        "--analysis-only",
        action="store_true",
        help="Fit models without rendering figures or tables.",
    )
    modes.add_argument(
        "--assets-only", action="store_true", help="Render from the supplied aggregate results."
    )
    args = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    if args.assets_only:
        render(RESULTS)
        return
    summary = check_sample()
    if args.check_only:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return
    print(f"Verified survey and sample counts. Main sample: {summary['flow']['main']:,}.")
    analyze()
    if not args.analysis_only:
        render(OUTPUT)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
