"""Reference tables of MATILDA's regression instance space, and their checks.

Reads the extracted instancespace-data.zip of the MATILDA regression page
(reference/matilda/regression/matilda_output/instancespace-data/, MATLAB
model.mat included) and writes reference/matilda/regression/parsed/:

- projection_matrix.csv (rows Z_1, Z_2; the 7 features as columns);
- footprints.csv (Area/Density/Purity, Good and Best, normalized);
- performance_svm.csv (svm_table.csv: avg/std on all and selected instances,
  probability of good, CV accuracy/precision/recall, BoxConstraint/KernelScale);
- options_matilda.json (model.opts, MATLAB names);
- indexes.csv (one-based rows of metadata_matilda.csv kept by MATILDA's
  selvars.fileidx; rebuilt from model.data.instlabels, the file itself is not
  in the zip).

Checks printed: each table against the values read off the page (PDF and the
screen transcription), the instance subset against metadata_matilda.csv (by
identifier and by values), the page's average performance against the
metadata columns on that subset (step 2), and every definition of "good"
(relative or absolute threshold) that reproduces the page's percentages (step 3).

    .venv-isa/bin/python scripts/parse_matilda_regression.py [--zipdir DIR] [--out DIR]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
REGRESSION = ROOT / "reference" / "matilda" / "regression"
ZIPDIR = REGRESSION / "matilda_output" / "instancespace-data"
METADATA = REGRESSION / "metadata_matilda.csv"
SCREEN_FOOTPRINTS = REGRESSION / "footprints_transcribed_from_screen.csv"

# values read off matilda_results.pdf (page 1: matrix; page 2: SVM table)
PDF_PROJECTION = {  # feature: (Z_1, Z_2)
    "n1": (0.5655, 0.5303), "c2": (-0.1581, 0.4419), "c5": (-0.3881, -0.1159),
    "l1_a": (0.318, -0.253), "m5": (-0.4138, -0.0987), "s1": (0.2884, -0.4519),
    "t2": (0.092, 0.2102),
}
PDF_SVM = {  # avg, std, % good, avg sel, std sel, accuracy, precision, recall, box, scale
    "adaboost": (0.211, 0.481, 0.122, 0.012, 0.001, 88.2, 73.0, 4.6, 0.001, 4.110),
    "bagging": (0.293, 2.655, 0.235, 0.020, 0.079, 78.8, 66.9, 19.5, 0.001, 0.293),
    "bayesian_ARD": (0.358, 2.839, 0.297, 0.674, 4.509, 76.5, 67.4, 40.9, 916.545, 4.332),
    "decision_tree": (0.289, 1.539, 0.088, 0.046, 0.134, 92.5, 71.1, 25.3, 0.001, 0.884),
    "grad_boost": (0.260, 1.630, 0.447, 0.113, 1.746, 66.1, 61.3, 65.7, 187.771, 4.238),
    "linear_svr": (1.615, 8.267, 0.126, None, None, 87.4, None, 0.0, 0.002, 0.280),
    "nu_svr": (0.323, 0.977, 0.164, 0.013, 0.000, 83.9, 69.2, 3.4, 0.001, 1.282),
    "random_forest": (0.290, 2.752, 0.233, 0.037, 0.098, 78.0, 66.8, 11.2, 0.002, 0.357),
    "Oracle": (0.118, 0.281, 1.000, None, None, None, None, None, None, None),
    # the page shows "—, 63.5, —"; the recall 39.6 of svm_table.csv is not on the page
    "Selector": (0.258, 2.485, 0.562, 0.243, 2.699, None, 63.5, None, None, None),
}


def _matlab_value(v):
    if hasattr(v, "_fieldnames"):
        return {f: _matlab_value(getattr(v, f)) for f in v._fieldnames}
    if isinstance(v, np.ndarray):
        return [_matlab_value(x) for x in v.tolist()] if v.dtype == object else v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def _max_diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both = ~(np.isnan(a) | np.isnan(b))
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return float("inf")
    return float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0


def good_definitions(y, target, decimals=3):
    """Every (definition, epsilon) whose share of good per algorithm, rounded to
    `decimals`, equals `target`. Minimization: relative = y / best - 1 <= eps,
    absolute = y <= eps. Relative epsilons on a 1e-4 grid in [0, 2]; absolute on
    every distinct value of y (the share only changes there)."""
    best = y.min(axis=1)
    best = np.where(best == 0, np.finfo(float).eps, best)
    rel = np.where(y == 0, np.finfo(float).eps, y) / best[:, None] - 1
    hits = []
    for name, values, grid in (
        ("relative", rel, np.round(np.arange(0, 2.0001, 1e-4), 4)),
        ("absolute", y, np.unique(y)),
    ):
        srt = np.sort(values, axis=0)
        n = len(values)
        share = np.stack([np.searchsorted(srt[:, j], grid, side="right") / n
                          for j in range(values.shape[1])], axis=1)
        ok = np.all(np.round(share, decimals) == target, axis=1)
        if ok.any():
            hits.append({"definition": name, "n_epsilons": int(ok.sum()),
                         "epsilon_min": float(grid[ok].min()), "epsilon_max": float(grid[ok].max())})
    return hits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--zipdir", type=Path, default=ZIPDIR)
    parser.add_argument("--metadata", type=Path, default=METADATA)
    parser.add_argument("--out", type=Path, default=REGRESSION / "parsed")
    args = parser.parse_args(argv)
    z = args.zipdir
    model = sio.loadmat(z / "model.mat", squeeze_me=True, struct_as_record=False)
    data, opts = model["data"], model["opts"]
    algos = [str(a) for a in data.algolabels]
    feats = [str(f) for f in data.featlabels]
    args.out.mkdir(parents=True, exist_ok=True)

    # step 1: tables
    proj = pd.read_csv(z / "projection_matrix.csv", index_col=0)
    proj.index = ["Z_1", "Z_2"]
    fp = pd.read_csv(z / "footprint_performance.csv", index_col=0)
    svm = pd.read_csv(z / "svm_table.csv", index_col=0)
    proj.to_csv(args.out / "projection_matrix.csv", index_label="Row")
    fp.to_csv(args.out / "footprints.csv", index_label="Row")
    svm.to_csv(args.out / "performance_svm.csv", index_label="Row")
    (args.out / "options_matilda.json").write_text(json.dumps(_matlab_value(opts), indent=2) + "\n")

    pdf_a = np.array([PDF_PROJECTION[f] for f in proj.columns]).T
    print(f"projection_matrix: features {list(proj.columns)}; max |zip - PDF| "
          f"{_max_diff(proj.to_numpy(), pdf_a):.2g}")
    screen = pd.read_csv(SCREEN_FOOTPRINTS, index_col=0)
    print(f"footprints: {len(fp)} algorithms x {fp.shape[1]} columns; max |zip - screen| "
          f"{_max_diff(fp.loc[screen.index, screen.columns].to_numpy(), screen.to_numpy()):.2g}")
    worst = {}
    for row, vals in PDF_SVM.items():
        file_vals = svm.loc[row].to_numpy(float)
        d = _max_diff(np.where([v is None for v in vals], np.nan, file_vals),
                      [np.nan if v is None else v for v in vals])
        worst[row] = d
    print(f"performance_svm: {len(svm)} rows; max |zip - PDF| per row {worst}")
    print(f"  cells empty in svm_table.csv: "
          f"{[(r, c) for r in svm.index for c in svm.columns if pd.isna(svm.loc[r, c]) and r not in ('Oracle',)]}")
    print(f"algorithms ({len(algos)}): {algos}")

    # instance subset
    meta = pd.read_csv(args.metadata)
    ids = meta.iloc[:, 0].astype(str)
    labels = [str(x) for x in data.instlabels]
    rows = pd.Index(ids).get_indexer(labels)
    coords = pd.read_csv(z / "coordinates.csv")
    print(f"\ninstances: model {len(labels)}, coordinates.csv {len(coords)} (same labels and order: "
          f"{list(coords.iloc[:, 0].astype(str)) == labels}); in metadata {int((rows >= 0).sum())}, "
          f"missing {int((rows < 0).sum())}; metadata order kept: {bool(np.all(np.diff(rows) > 0))}")
    pd.DataFrame({"index": rows + 1}).to_csv(args.out / "indexes.csv", index=False, header=False)
    sub = meta.iloc[rows]
    fcols, acols = [f"feature_{f}" for f in feats], [f"algo_{a}" for a in algos]
    print(f"  features: max |metadata - model.Xraw| {np.max(np.abs(sub[fcols].to_numpy() - data.Xraw)):.2g}; "
          f"algorithms: max |metadata - model.Yraw| {np.max(np.abs(sub[acols].to_numpy() - data.Yraw)):.2g}")
    dropped = meta.drop(index=meta.index[rows])
    print(f"  dropped {len(dropped)} instances, by source {dropped['source'].value_counts().to_dict()}; "
          f"kept by source {sub['source'].value_counts().to_dict()}")

    # step 2: average performance of the metadata columns on the subset
    y = sub[acols].to_numpy(float)
    avg, std = y.mean(axis=0), y.std(axis=0, ddof=1)
    best = y.min(axis=1)
    d_avg = _max_diff(np.round(avg, 3), svm.loc[algos, "Avg_Perf_all_instances"])
    d_std = _max_diff(np.round(std, 3), svm.loc[algos, "Std_Perf_all_instances"])
    print(f"\nstep 2: mean/std (ddof 1) of algo_* on the subset vs Avg/Std_Perf_all_instances: "
          f"max |diff| {d_avg:.3g} / {d_std:.3g}; oracle mean(min) {best.mean():.3f} "
          f"({best.std(ddof=1):.3f}) vs {svm.loc['Oracle', 'Avg_Perf_all_instances']} "
          f"({svm.loc['Oracle', 'Std_Perf_all_instances']})")
    full = meta[acols].to_numpy(float)
    print(f"  same on all {len(meta)} instances: adaboost mean {full[:, 0].mean():.3g} (page 0.211)")
    oracle = svm.loc["Oracle", "Avg_Perf_all_instances"]
    print(f"  direction: oracle {oracle} < every algorithm's average "
          f"({svm.loc[algos, 'Avg_Perf_all_instances'].min()} minimum): "
          f"{'lower is better' if oracle < svm.loc[algos, 'Avg_Perf_all_instances'].min() else 'undetermined'}")

    # step 3: definitions of good that reproduce the page's percentages
    target = svm.loc[algos, "Probability_of_good"].to_numpy(float)
    hits = good_definitions(y, target)
    print(f"\nstep 3: definitions of 'good' reproducing {dict(zip(algos, target))}: {hits}")
    eps = float(opts.perf.epsilon)
    rel = y / np.where(best == 0, np.finfo(float).eps, best)[:, None] - 1
    ybin = rel <= eps
    print(f"  model.opts.perf: MaxPerf {opts.perf.MaxPerf}, AbsPerf {opts.perf.AbsPerf}, epsilon {eps}; "
          f"y / best - 1 <= {eps} equals model.data.Ybin: {bool(np.array_equal(ybin, data.Ybin.astype(bool)))}")
    abin = pd.read_csv(z / "algorithm_bin.csv", index_col=0)
    print(f"  algorithm_bin.csv equals model.data.Ybin: "
          f"{bool(np.array_equal(abin.to_numpy(bool), data.Ybin.astype(bool)))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
