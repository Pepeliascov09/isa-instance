"""Prototype: PyMFE meta-features at the instance level on OpenML 458.

Loads analcatdata_authorship (OpenML id 458) with scikit-learn, drops the
BookID column (a book identifier, not a word count; see the report), runs
isaspace.instance_mfe on a small sample first and then on the whole dataset,
and writes to docs/pymfe_instance/:

- features_sample.csv, features_full.csv: one row per instance;
- timings.json: seconds per group for the sample and the full run, plus the
  failures (traceback text) if any;
- pyhard_portfolio.csv (with --pyhard): PyHard 2.2.4 measures and the
  out-of-fold portfolio of the IC7 (isaspace.performance) on the same data,
  for the comparison; comparison.csv: for each new feature, the Spearman
  correlation with n_wrong / ih and the most correlated PyHard measure.

Usage (the .venv, Python 3.11, which has pymfe and pyhard):
    SSL_CERT_FILE=$(.venv/bin/python -m certifi) .venv/bin/python \
        scripts/run_instance_mfe.py [--sample 100] [--pyhard]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isaspace.instance_mfe import extract_all  # noqa: E402

OUT = ROOT / "docs" / "pymfe_instance"
DATA_ID = 458
DROP = ["BookID"]
SEED = 42


def load():
    d = fetch_openml(data_id=DATA_ID, as_frame=True)
    X = d.data.drop(columns=[c for c in DROP if c in d.data.columns])
    y = d.target.astype(str)
    return X, y, d.details


def pyhard_and_portfolio(X, y):
    """PyHard measures (feature_*) and the IC7 portfolio (algo_*, proba_*,
    n_wrong, ih) on the same instances."""
    from joblib import parallel_backend

    from isaspace.intake import to_pyhard_frame
    from isaspace.measures import instance_measures
    from isaspace.performance import algo_performance

    df = to_pyhard_frame(X, y)
    os.environ["PYHARD_SEED"] = str(SEED)
    with parallel_backend("sequential"):
        measures = instance_measures(df, ccp_alpha=0.01)
    perf = algo_performance(df, n_folds=5, seed=SEED)
    table = pd.concat([measures, perf], axis=1)
    algo = [c for c in table.columns if c.startswith("algo_")]
    proba = [c for c in table.columns if c.startswith("proba_")]
    table["n_wrong"] = (1 - table[algo]).sum(axis=1).astype(int)
    table["ih"] = 1 - table[proba].mean(axis=1)
    return table


def compare(features, ref):
    """Spearman correlations of each new feature with the hardness targets and
    with the PyHard measures (the most correlated one)."""
    from scipy.stats import spearmanr

    pyhard = [c for c in ref.columns if c.startswith("feature_")]
    rows = []
    for col in features.columns:
        f = features[col].to_numpy(dtype=float)
        if np.nanstd(f) == 0:
            rows.append({"feature": col, "constant": True})
            continue
        best, best_rho = None, 0.0
        for p in pyhard:
            rho = spearmanr(f, ref[p], nan_policy="omit")[0]
            if np.isfinite(rho) and abs(rho) > abs(best_rho):
                best, best_rho = p, rho
        rows.append({
            "feature": col, "constant": False,
            "rho_n_wrong": spearmanr(f, ref["n_wrong"], nan_policy="omit")[0],
            "rho_ih": spearmanr(f, ref["ih"], nan_policy="omit")[0],
            "closest_pyhard": best.replace("feature_", "") if best else "",
            "rho_closest_pyhard": best_rho,
        })
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=100)
    ap.add_argument("--pyhard", action="store_true", help="also run PyHard + portfolio and compare")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, details = load()
    print(f"{details['name']} v{details['version']}: {X.shape}, classes {y.value_counts().to_dict()}")
    Xv, yv = X.to_numpy(dtype=float), y.to_numpy()
    log = {"dataset": {"id": DATA_ID, "name": details["name"], "n_instances": int(X.shape[0]),
                       "n_attributes": int(X.shape[1]), "dropped": DROP}}

    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(yv), size=min(args.sample, len(yv)), replace=False))
    start = time.perf_counter()
    table, timings, failures = extract_all(Xv[idx], yv[idx])
    table.index = X.index[idx]
    table.to_csv(OUT / "features_sample.csv", index_label="instance")
    log["sample"] = {"n": int(len(idx)), "total_s": round(time.perf_counter() - start, 2),
                     "timings_s": timings, "failures": failures, "n_features": int(table.shape[1])}
    print("sample:", log["sample"]["total_s"], "s", timings, "failures:", list(failures))

    start = time.perf_counter()
    table, timings, failures = extract_all(Xv, yv)
    table.index = X.index
    table.to_csv(OUT / "features_full.csv", index_label="instance")
    log["full"] = {"n": int(len(yv)), "total_s": round(time.perf_counter() - start, 2),
                   "timings_s": timings, "failures": failures, "n_features": int(table.shape[1]),
                   "nan_per_feature": {c: int(v) for c, v in table.isna().sum().items() if v}}
    print("full:", log["full"]["total_s"], "s", timings, "failures:", list(failures))

    if args.pyhard:
        start = time.perf_counter()
        ref = pyhard_and_portfolio(X, y)
        ref.index = X.index
        ref.to_csv(OUT / "pyhard_portfolio.csv", index_label="instance")
        log["pyhard_portfolio_s"] = round(time.perf_counter() - start, 2)
        comp = compare(table, ref)
        comp.to_csv(OUT / "comparison.csv", index=False)
        print("pyhard + portfolio:", log["pyhard_portfolio_s"], "s")
    (OUT / "timings.json").write_text(json.dumps(log, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
