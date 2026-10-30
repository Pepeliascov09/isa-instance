"""The engine's raw-performance Box-Cox (raw_perf_boxcox, MATILDA's MATLAB code of 2020).

- boxcox_raw_performance on a small matrix (zeros, NaN, negative values);
- against MATILDA's regression page, when its zip is extracted under
  reference/matilda/regression/matilda_output/instancespace-data/ (not in git;
  skipped otherwise): same lambdas as model.mat and algorithm_process.csv;
- the engine on iris with a relative threshold, with and without the option
  (a few seconds each): algorithm_process.csv is the function's output, y_bin
  is untouched, run_info.json records it (with an absolute threshold the
  option only changes instancespace's shift by the minimum, 0 in iris);
- the UI's command line.

Needs the .venv-isa.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

engine = pytest.importorskip("isaspace.engine")
from isaspace.ui import runner  # noqa: E402

IRIS = ROOT / "resultados" / "isa" / "iris" / "metadata.csv"
RELATIVE = {"perf": {"AbsPerf": False, "epsilon": 0.05}}
REGRESSION = ROOT / "reference" / "matilda" / "regression"
MATILDA = REGRESSION / "matilda_output" / "instancespace-data"


def test_function_on_a_small_matrix():
    rng = np.random.default_rng(0)
    y = rng.lognormal(size=(200, 3))
    y[:5, 0] = 0.0
    y[7, 2] = np.nan
    out, rec = engine.boxcox_raw_performance(y)
    assert rec["zeros_replaced_by_eps"] == 5 and rec["fitted_on_instances"] == 200
    assert np.isnan(out[7, 2]) and np.isfinite(np.delete(out[:, 2], 7)).all()
    for j in range(3):
        col = out[~np.isnan(out[:, j]), j]
        assert abs(col.mean()) < 1e-12 and abs(col.std(ddof=1) - 1) < 1e-12
        raw = np.where(y[:, j] == 0, np.finfo(float).eps, y[:, j])
        assert abs(rec["lambda"][j] - stats.boxcox_normmax(raw[~np.isnan(raw)], method="mle")) < 1e-3
    with pytest.raises(ValueError, match=">= 0"):
        engine.boxcox_raw_performance(-y)


@pytest.mark.skipif(not (MATILDA / "model.mat").is_file(), reason="MATILDA's zip not extracted")
def test_reproduces_matilda_algorithm_process():
    import scipy.io as sio
    model = sio.loadmat(MATILDA / "model.mat", squeeze_me=True, struct_as_record=False)
    algos = [str(a) for a in model["data"].algolabels]
    meta = pd.read_csv(REGRESSION / "metadata_matilda.csv")
    out, rec = engine.boxcox_raw_performance(meta[[f"algo_{a}" for a in algos]].to_numpy(float))
    rows = np.loadtxt(REGRESSION / "parsed" / "indexes.csv", dtype=int) - 1
    matilda = pd.read_csv(MATILDA / "algorithm_process.csv", index_col=0)[algos].to_numpy(float)
    np.testing.assert_allclose(rec["lambda"], model["norm"].lambdaY, rtol=0, atol=1e-9)
    np.testing.assert_allclose(out[rows], matilda, rtol=0, atol=1e-12)


@pytest.fixture(scope="module")
def iris_runs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("raw_boxcox")
    engine.run_instancespace(IRIS, folder / "relative", options=RELATIVE)
    engine.run_instancespace(IRIS, folder / "raw", options=RELATIVE, raw_perf_boxcox=True)
    return folder / "relative", folder / "raw"


def test_engine_writes_the_raw_boxcox(iris_runs):
    relative, raw = iris_runs
    meta = pd.read_csv(IRIS, dtype={"instances": str}).set_index("instances")
    process = pd.read_csv(raw / "algorithm_process.csv", dtype={"Row": str}).set_index("Row")
    expected, _ = engine.boxcox_raw_performance(
        meta.loc[process.index, [f"algo_{a}" for a in process.columns]].to_numpy(float))
    np.testing.assert_allclose(process.to_numpy(float), expected, rtol=0, atol=1e-12)
    before = pd.read_csv(relative / "algorithm_process.csv", dtype={"Row": str}).set_index("Row")
    assert not np.allclose(before.to_numpy(float), process.to_numpy(float))
    for name in ("algorithm_bin.csv", "portfolio.csv", "beta_easy.csv"):
        assert (relative / name).read_text() == (raw / name).read_text(), name


def test_run_info_records_the_option(iris_runs):
    relative, raw = iris_runs
    assert json.loads((relative / "run_info.json").read_text())["perf_boxcox"] == {"mode": "instancespace"}
    rec = json.loads((raw / "run_info.json").read_text())["perf_boxcox"]
    assert rec["mode"] == "raw (MATLAB 2020)" and len(rec["lambda"]) == 6


def test_option_excludes_preproc(tmp_path):
    with pytest.raises(ValueError, match="both replace"):
        engine.run_instancespace(IRIS, tmp_path / "out", preproc="paper-mlc2018",
                                 raw_perf_boxcox=True)


def test_runner_command():
    assert "--raw-perf-boxcox" not in runner.command("m.csv", "out", {})
    assert runner.command("m.csv", "out", {}, raw_perf_boxcox=True)[-1] == "--raw-perf-boxcox"
    cmd = runner.command("m.csv", "out", {}, orient=False, raw_perf_boxcox=True)
    assert cmd[-2:] == ["--no-orient", "--raw-perf-boxcox"]
