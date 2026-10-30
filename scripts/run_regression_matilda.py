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

With selvars.fileidx, instancespace 0.3.0 keeps every metadata label in
Model.data.inst_labels; the engine filters them before writing
(run_info.json["instance_subset"]). ``--raw-perf-boxcox`` adds the engine's
Box-Cox of the raw performance, as MATILDA's MATLAB code of 2020
(run_info.json["perf_boxcox"]).

    .venv-isa/bin/python scripts/run_regression_matilda.py [--outdir DIR] [--raw-perf-boxcox]
"""

import argparse
import json
import sys
from pathlib import Path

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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--outdir", type=Path, default=None,
                        help="default runs/regression_matilda_compat (with --raw-perf-boxcox: "
                             "runs/regression_matilda_compat_rawy)")
    parser.add_argument("--raw-perf-boxcox", action="store_true")
    args = parser.parse_args(argv)
    from isaspace import engine
    outdir = args.outdir or ROOT / "runs" / ("regression_matilda_compat_rawy" if args.raw_perf_boxcox
                                             else "regression_matilda_compat")
    argv = ["--metadata", str(METADATA), "--outdir", str(outdir), "--upstream-compat",
            "--options", json.dumps(OPTIONS)]
    return engine.main(argv + (["--raw-perf-boxcox"] if args.raw_perf_boxcox else []))


if __name__ == "__main__":
    sys.exit(main())
