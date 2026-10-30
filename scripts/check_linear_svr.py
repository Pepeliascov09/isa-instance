"""Why MATILDA's regression page never selects linear_svr: data or tuning?

On MATILDA's own outputs (instancespace-data.zip: coordinates.csv,
algorithm_raw.csv, algorithm_bin.csv, portfolio_svm.csv, svm_table.csv):

- the distribution of linear_svr's raw NMAE (what drives mean 1.615, std 8.267);
- the page's SVM (RBF, BoxConstraint 0.002, KernelScale 0.280 on the z-scored
  coordinates, sklearn gamma = 1 / KernelScale^2) refitted by 5-fold CV: does
  it predict any instance as good?
- the same SVM over a small grid of C and KernelScale, with and without
  balanced class weights, scored by ROC AUC, precision and recall (one CV pass
  per setting: the binary SVC predicts the sign of its decision function): is
  there any signal for linear_svr's good instances in the 2D space?
- a k-nearest-neighbour AUC as a model-free measure of that signal, for every
  algorithm (to compare linear_svr with the others).

    .venv-isa/bin/python scripts/check_linear_svr.py [--zipdir DIR]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
ZIPDIR = ROOT / "reference" / "matilda" / "regression" / "matilda_output" / "instancespace-data"
SEED = 0


def _cv(model, z, y, method="predict"):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return cross_val_predict(model, z, y, cv=folds, method=method)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--zipdir", type=Path, default=ZIPDIR)
    args = parser.parse_args(argv)
    d = args.zipdir
    coords = pd.read_csv(d / "coordinates.csv", index_col=0)
    raw = pd.read_csv(d / "algorithm_raw.csv", index_col=0).loc[coords.index]
    ybin = pd.read_csv(d / "algorithm_bin.csv", index_col=0).loc[coords.index].astype(bool)
    svm = pd.read_csv(d / "svm_table.csv", index_col=0)
    sel = pd.read_csv(d / "portfolio_svm.csv", index_col=0).loc[coords.index].iloc[:, 0]
    algos = list(raw.columns)
    z = coords.to_numpy(float)
    z = (z - z.mean(axis=0)) / z.std(axis=0, ddof=1)

    v = raw["linear_svr"].to_numpy(float)
    q = np.quantile(v, [0.5, 0.9, 0.99])
    top = np.argsort(v)[::-1][: int(0.01 * len(v))]
    keep = np.setdiff1d(np.arange(len(v)), top)
    print(f"linear_svr NMAE: median {q[0]:.3f}, p90 {q[1]:.3f}, p99 {q[2]:.3f}, max {v.max():.1f}; "
          f"mean {v.mean():.3f}, std {v.std(ddof=1):.3f}; without the top 1% ({len(top)}): "
          f"mean {v[keep].mean():.3f}, std {v[keep].std(ddof=1):.3f}")
    others = raw.drop(columns="linear_svr").median(axis=1).to_numpy(float)
    print(f"  on the top 1%: median of the other algorithms {np.median(others[top]):.3f}; "
          f"linear_svr / that median: median ratio {np.median(v[top] / others[top]):.1f}")
    print(f"  medians of every algorithm: {raw.median().round(3).to_dict()}")
    counts = sel.value_counts().sort_index()
    print(f"portfolio_svm (one-based, 0 = none): {counts.to_dict()}; "
          f"linear_svr is algorithm {algos.index('linear_svr') + 1}")

    y = ybin["linear_svr"].to_numpy(bool)
    box, scale = svm.loc["linear_svr", ["BoxConstraint", "KernelScale"]].astype(float)
    pred = _cv(SVC(C=box, gamma=1 / scale**2, kernel="rbf"), z, y, method="decision_function") > 0
    print(f"\npage SVM for linear_svr (C {box}, KernelScale {scale}), 5-fold CV: "
          f"{int(pred.sum())} of {len(y)} predicted good; accuracy {np.mean(pred == y):.3f} "
          f"(share of bad {1 - y.mean():.3f})")

    rows = []
    for weight in (None, "balanced"):
        for c in (0.002, 1, 100):
            for s in (0.28, 1):
                model = SVC(C=c, gamma=1 / s**2, kernel="rbf", class_weight=weight)
                score = _cv(model, z, y, method="decision_function")
                p = score > 0
                rows.append({"weights": weight or "none", "C": c, "KernelScale": s,
                             "auc": roc_auc_score(y, score), "n_pred_good": int(p.sum()),
                             "precision": precision_score(y, p, zero_division=0),
                             "recall": recall_score(y, p), "accuracy": float(np.mean(p == y))})
    grid = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\nSVM grid for linear_svr (5-fold CV):")
    print(grid.round(3).to_string(index=False))

    print("\nkNN (k=25) 5-fold AUC of 'good' from the 2D coordinates, per algorithm:")
    for a in algos:
        ya = ybin[a].to_numpy(bool)
        proba = _cv(KNeighborsClassifier(n_neighbors=25), z, ya, method="predict_proba")[:, 1]
        print(f"  {a:14s} share good {ya.mean():.3f}  AUC {roc_auc_score(ya, proba):.3f}  "
              f"page SVM precision {svm.loc[a, 'CV_model_precision']} recall {svm.loc[a, 'CV_model_recall']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
