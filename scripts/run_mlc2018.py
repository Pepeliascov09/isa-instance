"""Runs of the engine for the reproduction of Muñoz et al. (2018), Mach Learn
107:109-147, on reference/matilda/ml_classification/metadata.csv.

Three configurations (CONFIGS), all with ``--upstream-compat`` (instancespace
defaults overridden only by the options below, no TRACE jitter, no standard
rotation):

- mlc_library_defaults: instancespace defaults; perf written out explicitly
  (minimize, absolute, epsilon 0.2), which are already the library defaults.
- mlc_paper_options: every paper option with an instancespace equivalent
  (reference/matilda/ml_classification/paper_reference.json), with
  instancespace's automatic PRELIM.
- mlc_paper_faithful: mlc_paper_options plus ``--preproc paper-mlc2018`` (the
  exact Sect. 6.1 preprocessing; automatic PRELIM off).

``--ablation`` also writes ABLATION, the chain from mlc_library_defaults to
mlc_paper_faithful that changes one option per step, to <runs>/mlc_ablation/.
``--check-determinism`` runs every configuration a second time in a temporary
folder and compares every file byte for byte (run_info.json without
generated_at and timings_s).

Needs the .venv-isa:
    .venv-isa/bin/python scripts/run_mlc2018.py [--runs runs] [--ablation] [--check-determinism]
"""

import argparse
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "reference" / "matilda" / "ml_classification" / "metadata.csv"

PERF = {"MaxPerf": False, "AbsPerf": True, "epsilon": 0.2}
PAPER_OPTIONS = {
    "perf": {**PERF, "betaThreshold": 0.5},
    "sifted": {"flag": False},
    "pilot": {"analytic": False, "ntries": 30},
    "trace": {"usesim": False, "PI": 0.75},
}
CONFIGS = {
    "mlc_library_defaults": {"options": {"perf": PERF}, "preproc": None},
    "mlc_paper_options": {"options": PAPER_OPTIONS, "preproc": None},
    "mlc_paper_faithful": {
        "options": {**PAPER_OPTIONS, "auto": {"preproc": False}},
        "preproc": "paper-mlc2018",
    },
}


def _with(options, group, key, value):
    out = copy.deepcopy(options)
    out.setdefault(group, {})[key] = value
    return out


def _ablation():
    """One option changed per step, from mlc_library_defaults to mlc_paper_faithful."""
    steps = []
    opts = copy.deepcopy(CONFIGS["mlc_library_defaults"]["options"])
    for name, group, key, value in [
        ("01_beta_0.5", "perf", "betaThreshold", 0.5),
        ("02_sifted_off", "sifted", "flag", False),
        ("03_pilot_ntries_30", "pilot", "ntries", 30),
        ("04_usesim_false", "trace", "usesim", False),
        ("05_purity_0.75", "trace", "PI", 0.75),
    ]:
        opts = _with(opts, group, key, value)
        steps.append((name, {"options": opts, "preproc": None}))
    steps.append(("06_preproc_paper", {"options": _with(opts, "auto", "preproc", False),
                                       "preproc": "paper-mlc2018"}))
    return steps


ABLATION = _ablation()


def run_engine(outdir, config, metadata=METADATA):
    """python -m isaspace.engine --upstream-compat with this configuration."""
    cmd = [sys.executable, "-m", "isaspace.engine", "--metadata", str(metadata),
           "--outdir", str(outdir), "--upstream-compat",
           "--options", json.dumps(config["options"])]
    if config["preproc"]:
        cmd += ["--preproc", config["preproc"]]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"engine failed for {outdir}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")


VOLATILE = ("generated_at", "timings_s")


def differing_files(a, b):
    """Files that differ between two run folders (run_info.json without VOLATILE)."""
    names = sorted({p.name for p in Path(a).iterdir()} | {p.name for p in Path(b).iterdir()})
    out = []
    for n in names:
        pa, pb = Path(a) / n, Path(b) / n
        if not (pa.is_file() and pb.is_file()):
            out.append(n)
        elif n == "run_info.json":
            ia, ib = json.loads(pa.read_text()), json.loads(pb.read_text())
            if {k: v for k, v in ia.items() if k not in VOLATILE} != \
               {k: v for k, v in ib.items() if k not in VOLATILE}:
                out.append(n)
        elif pa.read_bytes() != pb.read_bytes():
            out.append(n)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", default=str(ROOT / "runs"))
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--check-determinism", action="store_true")
    args = parser.parse_args(argv)
    runs = Path(args.runs)
    todo = [(runs / name, cfg) for name, cfg in CONFIGS.items()]
    if args.ablation:
        todo += [(runs / "mlc_ablation" / name, cfg) for name, cfg in ABLATION]
    failed = False
    for outdir, cfg in todo:
        run_engine(outdir, cfg)
        line = f"{outdir.relative_to(runs)}: ok"
        if args.check_determinism:
            with tempfile.TemporaryDirectory() as tmp:
                run_engine(Path(tmp) / "again", cfg)
                diff = differing_files(outdir, Path(tmp) / "again")
            line += "; second run identical" if not diff else f"; second run DIFFERS in {diff}"
            failed |= bool(diff)
        print(line, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
