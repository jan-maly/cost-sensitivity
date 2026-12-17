"""
Compute the Spearman rank correlation between project cost and number of
approvals, for every .pb (Pabulib) file in a given folder.

Usage:
    python spearman_rank.py ./data/poland/unused [--out results.csv]
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from pabutools.election import parse_pabulib


def compute_instance_correlation(pb_path: Path):
    """
    Parse a single .pb file and compute the Spearman correlation between
    project cost and number of approvals.

    Returns a dict with results, or a dict with an 'error' key if the file
    could not be parsed or had too few projects to compute a correlation.
    """
    try:
        instance, profile = parse_pabulib(str(pb_path))
    except Exception as e:
        return {"file": pb_path.name, "error": f"parse error: {e}"}

    projects = list(instance)
    if len(projects) < 2:
        return {"file": pb_path.name, "error": "fewer than 2 projects"}

    approval_counts = Counter()
    try:
        for ballot in profile:
            # ballot is a set-like collection of approved Project objects
            for project in ballot:
                approval_counts[project] += 1
    except Exception as e:
        return {"file": pb_path.name, "error": f"could not read profile: {e}"}

    costs = [float(p.cost) for p in projects]
    approvals = [approval_counts.get(p, 0) for p in projects]

    # Guard against degenerate cases where correlation is undefined
    # (e.g. all costs identical, or all approval counts identical).
    if len(set(costs)) < 2 or len(set(approvals)) < 2:
        return {
            "file": pb_path.name,
            "n_projects": len(projects),
            "error": "zero variance in cost or approvals",
        }

    rho, pvalue = spearmanr(costs, approvals)

    return {
        "file": pb_path.name,
        "n_projects": len(projects),
        "spearman_rho": rho,
        "pvalue": pvalue,
        "sign": "positive" if rho > 0 else ("negative" if rho < 0 else "zero"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=str, help="Folder containing .pb files")
    parser.add_argument(
        "--out",
        type=str,
        default="spearman_results.csv",
        help="Output CSV path (default: spearman_results.csv)",
    )
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        print(f"Not a directory: {folder}", file=sys.stderr)
        sys.exit(1)

    pb_files = sorted(folder.glob("*.pb"))
    if not pb_files:
        print(f"No .pb files found in {folder}", file=sys.stderr)
        sys.exit(1)

    results = [compute_instance_correlation(f) for f in pb_files]
    df = pd.DataFrame(results)
    df.to_csv(args.out, index=False)

    n_ok = df["error"].isna().sum() if "error" in df.columns else len(df)
    n_positive = (df.get("sign") == "positive").sum() if "sign" in df.columns else 0
    print(f"Processed {len(pb_files)} files: {n_ok} succeeded.")
    if n_ok:
        print(f"Positive Spearman correlation: {n_positive} / {n_ok}")
    print(f"Full results written to: {args.out}")

    if "error" in df.columns and df["error"].notna().any():
        print("\nFiles with errors/warnings:")
        for _, row in df[df["error"].notna()].iterrows():
            print(f"  {row['file']}: {row['error']}")


if __name__ == "__main__":
    main()