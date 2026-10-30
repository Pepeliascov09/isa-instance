"""Engine run with the options of MATILDA's regression page (step 4 of the
regression validation).

The options come from the page's model.mat (reference/matilda/regression/
parsed/options_matilda.json), mapped to instancespace 0.3.0 in OPTIONS; the
run uses ``upstream_compat`` (library defaults under OPTIONS, no jitter, no
standard rotation) and writes runs/regression_matilda_compat/.

Mapping (MATLAB -> instancespace), source in brackets:
- perf MaxPerf 0, AbsPerf 0, epsilon 0.05, general.betaThreshold 0.55 [model.mat]
- auto.preproc, bound.flag, norm.flag = 1 [model.mat]
- selvars.algos (8), selvars.feats (7), fileidxflag 1 with the rebuilt
  parsed/indexes.csv [model.mat; the index file itself is not in the zip]
- clust.flag 0 -> sifted.k = 7: with k >= number of features SIFTED skips the
  clustering selection (stages/sifted.py:646) and keeps the correlation
  filter [mapped; instancespace has no clustering switch]
- pilot.analytic 0, pilot.ntries 30 [model.mat]
- cloister pval 0.05, cthres 0.7 [model.mat; equal to the defaults]
- pythia cvfolds 5, useweights 0 [model.mat]; tuning: instancespace default
  (sobol, 20 iterations) [default: the MATLAB grid options cvgrid/mincvgrid/
  maxcvgrid have no equivalent]
- trace usesim 0, PI 0.75 [model.mat]; RHO 10, PCTILE 0.3 [no equivalent]
- diversity.flag/threshold, corr.threshold [no equivalent]

instancespace 0.3.0 bug worked around here (reproduced on iris with a 75-row
index file): with selvars.fileidx, model.data.inst_labels keeps every label of
the metadata while x, y, z and the rest keep only the subset, and
Model.save_to_csv fails ("Shape of passed values is (4855, 2), indices imply
(7693, 2)"). This script wraps Model.save_to_csv to replace inst_labels (and
s) by the rows of the index file before writing; nothing else is changed.

    .venv-isa/bin/python scripts/run_regression_matilda.py [--outdir runs/regression_matilda_compat]
"""

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REGRESSION = ROOT / "reference" / "matilda" / "regression"
METADATA = REGRESSION / "metadata_matilda.csv"
INDEXES = REGRESSION / "parsed" / "indexes.csv"

FEATS = ["n1", "c2", "c5", "l1_a", "m5", "s1", "t2"]
ALGOS = ["grad_boost", "bayesian_ARD", "bagging", "random_forest", "nu_svr", "linear_svr",
         "adaboost", "decision_tree"]
OPTIONS = {
    "perf": {"MaxPerf": False, "AbsPerf": False, "epsilon": 0.05, "betaThreshold": 0.55},
    "auto": {"preproc": True}, "bound": {"flag": True}, "norm": {"flag": True},
    "selvars": {"feats": [f"feature_{f}" for f in FEATS], "algos": [f"algo_{a}" for a in ALGOS],
                "fileidxflag": True, "fileidx": str(INDEXES)},
    "sifted": {"flag": True, "k": 7},
    "pilot": {"analytic": False, "ntries": 30},
    "cloister": {"pval": 0.05, "cthres": 0.7},
    "pythia": {"cvfolds": 5, "useweights": False},
    "trace": {"usesim": False, "PI": 0.75},
}


def _subset_labels_on_save(indexes):
    """Wrap Model.save_to_csv so that data.inst_labels and data.s follow the subset."""
    from instancespace.model import Model
    original = Model.save_to_csv
    rows = np.loadtxt(indexes, dtype=int, ndmin=1) - 1

    def save_to_csv(self, output_directory):
        data = self.data
        n = np.asarray(data.x).shape[0]
        if len(data.inst_labels) != n:
            mask = np.zeros(len(data.inst_labels), dtype=bool)
            mask[rows] = True
            if int(mask.sum()) != n:
                raise RuntimeError(f"index file has {mask.sum()} rows, the model {n}")
            s = None if data.s is None or len(data.s) == n else data.s[mask]
            object.__setattr__(self, "data", dataclasses.replace(
                data, inst_labels=data.inst_labels[mask], s=s))
        return original(self, output_directory)

    Model.save_to_csv = save_to_csv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--outdir", type=Path, default=ROOT / "runs" / "regression_matilda_compat")
    args = parser.parse_args(argv)
    from isaspace import engine
    _subset_labels_on_save(INDEXES)
    return engine.main(["--metadata", str(METADATA), "--outdir", str(args.outdir),
                        "--upstream-compat", "--options", __import__("json").dumps(OPTIONS)])


if __name__ == "__main__":
    sys.exit(main())
