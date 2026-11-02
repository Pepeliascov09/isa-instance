"""The engine's invariant TRACE (invariant_trace / --invariant-trace).

On iris's projection (resultados/is/iris, 150 instances, a few seconds):

- without the option, the legacy TRACE summary changes under every kind of
  linear map of z (a determinant-1 stretch, a shear, rotations, a reflection,
  and compositions): this is the fact the option exists for;
- with the option, the summary is the same under all of them (to 1e-9: the
  whitening and the rotated coordinates carry floating-point noise);
- the reflection rule flips the mirror exactly when the input is mirrored;
- the engine on iris with the option: coordinates_trace.csv in the invariant
  frame (covariance identity), footprint_performance.csv equal to
  invariant_trace_footprints on it, run_info.json records everything, and the
  post-hoc orientation leaves the TRACE frame alone.

Needs the .venv-isa.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

engine = pytest.importorskip("isaspace.engine")
from instancespace.data.options import InstanceSpaceOptions  # noqa: E402
from instancespace.stages.trace import TraceStage  # noqa: E402

from isaspace.ui import runner  # noqa: E402

IRIS_RUN = ROOT / "resultados" / "is" / "iris"
IRIS_METADATA = ROOT / "resultados" / "isa" / "iris" / "metadata.csv"
ROT = engine.rotation_matrix
MAPS = {
    "stretch": np.diag([2.0, 0.5]),
    "shear": np.array([[1.0, 1.0], [0.0, 1.0]]),
    "rot30": ROT(np.radians(30)),
    "rot90": ROT(np.pi / 2),
    "rot180": -np.eye(2),
    "reflection": np.diag([1.0, -1.0]),
    "shear_rot30": np.array([[1.0, 1.0], [0.0, 1.0]]) @ ROT(np.radians(30)),
    "reflection_stretch": np.diag([1.0, -1.0]) @ np.diag([2.0, 0.5]),
}


def _bool(df):
    return df.apply(lambda s: s.astype(str).str.strip().str.lower().isin(["true", "1"]))


@pytest.fixture(scope="module")
def iris():
    z = pd.read_csv(IRIS_RUN / "coordinates.csv", index_col=0)[["z_1", "z_2"]].to_numpy(float)
    y_bin = _bool(pd.read_csv(IRIS_RUN / "algorithm_bin.csv", index_col=0))
    p = pd.read_csv(IRIS_RUN / "portfolio.csv", index_col=0).iloc[:, 0].to_numpy(int)
    beta = _bool(pd.read_csv(IRIS_RUN / "beta_easy.csv", index_col=0)).iloc[:, 0].to_numpy()
    opts = InstanceSpaceOptions.from_dict(json.loads(json.dumps(engine.DEFAULT_OPTIONS)))
    return {"z": z, "y_bin": y_bin.to_numpy(), "p": p, "beta": beta, "algos": list(y_bin.columns),
            "opts": opts}


def _summary(trace_out):
    good = [(fp.area, fp.purity) for fp in trace_out.good]
    best = [(fp.area, fp.purity) for fp in trace_out.best]
    space = trace_out.space.area
    return np.array([[g[0] / space, g[1], b[0] / space, b[1]] for g, b in zip(good, best)])


def _stock(d, z):
    opts = d["opts"]
    out = TraceStage(z, d["y_bin"], d["p"] - 1, d["beta"], d["algos"], opts.trace, opts.parallel,
                     opts.general)._trace_legacy()                               # noqa: SLF001
    return _summary(out)


def _invariant(d, z):
    z_inv, _ = engine.invariant_frame(z, d["y_bin"])
    return _summary(engine.invariant_trace_footprints(z_inv, d["y_bin"], d["p"], d["beta"],
                                                      d["algos"], d["opts"]))


@pytest.mark.parametrize("name", list(MAPS))
def test_stock_trace_changes_under_the_map(iris, name):
    base = _stock(iris, iris["z"])
    mapped = _stock(iris, iris["z"] @ MAPS[name].T)
    assert np.abs(mapped - base).max() > 1e-3


@pytest.mark.parametrize("name", list(MAPS))
def test_invariant_trace_is_the_same_under_the_map(iris, name):
    base = _invariant(iris, iris["z"])
    mapped = _invariant(iris, iris["z"] @ MAPS[name].T)
    np.testing.assert_allclose(mapped, base, rtol=0, atol=1e-9)


def test_reflection_rule_fixes_the_mirror(iris):
    z_a, rec_a = engine.invariant_frame(iris["z"], iris["y_bin"])
    z_b, rec_b = engine.invariant_frame(iris["z"] @ np.diag([1.0, -1.0]), iris["y_bin"])
    assert rec_a["reflection"]["applied"] != rec_b["reflection"]["applied"]
    assert rec_a["reflection"]["value_after"] <= 0 and rec_b["reflection"]["value_after"] <= 0
    assert not rec_a["reflection"]["tie"]
    np.testing.assert_allclose(z_a, z_b, atol=1e-12)
    np.testing.assert_allclose(np.cov(z_a, rowvar=False), np.eye(2), atol=1e-7)   # 8-decimal rounding


def test_canonical_polygon_and_isotropic_radius(iris):
    from shapely.geometry import Polygon
    square = Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])            # clockwise
    canon = engine.canonical_polygon(square)
    assert canon.exterior.is_ccw and canon.equals(square)
    rotated = engine.canonical_polygon(Polygon(np.asarray(square.exterior.coords)[:-1] @ ROT(np.pi / 2).T))
    assert rotated.equals_exact(engine.canonical_polygon(
        Polygon(np.asarray(canon.exterior.coords)[:-1] @ ROT(np.pi / 2).T)), 1e-12)
    z = iris["z"]
    eps = [engine.isotropic_epsilon(z @ ROT(t).T, 5) for t in (0.0, 0.7, np.pi / 2)]
    assert max(eps) - min(eps) < 1e-9
    assert eps[0] != pytest.approx(TraceStage.epsilon(z @ ROT(0.7).T, 5), rel=1e-6)


@pytest.fixture(scope="module")
def iris_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("invariant") / "iris"
    engine.run_instancespace(IRIS_METADATA, out, invariant_trace=True)
    return out


def test_engine_writes_the_invariant_frame(iris_run):
    info = json.loads((iris_run / "run_info.json").read_text())
    inv = info["invariant_trace"]
    assert inv["enabled"] and inv["reflection"]["value_after"] <= 0
    assert {"whitening", "orientation", "reflection", "trace"} <= set(inv)
    zt = pd.read_csv(iris_run / "coordinates_trace.csv", dtype={"Row": str}).set_index("Row")
    np.testing.assert_allclose(np.cov(zt.to_numpy(float), rowvar=False), np.eye(2), atol=1e-7)
    assert "coordinates_trace.csv" not in info["orientation"]["rotated_files"]
    assert not any(f.startswith("footprint_") for f in info["orientation"]["rotated_files"])
    # footprint_performance.csv is InvariantTrace's on coordinates_trace.csv
    y_bin = _bool(pd.read_csv(iris_run / "algorithm_bin.csv", dtype={"Row": str}).set_index("Row"))
    p = pd.read_csv(iris_run / "portfolio.csv", dtype={"Row": str}).set_index("Row").iloc[:, 0].to_numpy(int)
    beta = _bool(pd.read_csv(iris_run / "beta_easy.csv", dtype={"Row": str}).set_index("Row")).iloc[:, 0].to_numpy()
    opts = InstanceSpaceOptions.from_dict(json.loads((iris_run / "run_options.json").read_text()))
    out = engine.invariant_trace_footprints(zt.to_numpy(float), y_bin.to_numpy(), p, beta,
                                            list(y_bin.columns), opts)
    written = pd.read_csv(iris_run / "footprint_performance.csv", index_col=0)
    expected = out.summary.set_index("Algorithm")[written.columns]
    np.testing.assert_allclose(written.to_numpy(float), expected.to_numpy(float), atol=1e-9)
    # the loader accepts the folder (coordinates_trace.csv without jitter)
    from isaspace.ui.loader_is import load_is_output
    assert load_is_output(iris_run).coordinates_trace is not None


def test_runner_command():
    assert "--invariant-trace" not in runner.command("m.csv", "out", {})
    assert runner.command("m.csv", "out", {}, invariant_trace=True)[-1] == "--invariant-trace"


# --------------------------------------------------------------------------- #
# near duplicates in the invariant frame (reports/regression/trace_robustness.md, 4a)
# --------------------------------------------------------------------------- #
NEAR_DUPLICATES = ROOT / "tests" / "data" / "invariant_trace_near_duplicates.npz"


@pytest.fixture(scope="module")
def noisy_regression():
    """Two clouds of the regression robustness test (7,693 instances, the MATILDA
    page's projection of our PRELIM plus Gaussian noise of 1e-8 of the cloud's
    amplitude, seeds 15 and 18) in which, without the merge, the 31 duplicated
    instances end 1-2e-8 apart on the frame's 1e-8 grid, qhull drops one of them
    as coplanar and the alpha shape of the whole space is empty."""
    data = np.load(NEAR_DUPLICATES)
    return {"y_bin": data["y_bin"], "clouds": {15: data["z_seed15"], 18: data["z_seed18"]}}


def _old_frame(z, y_bin):
    """The frame before the near-duplicate merge: whitening, orientation,
    reflection, rounding (no merge)."""
    mean, w = engine.whitening(z)
    zw = (np.asarray(z, dtype=float) - mean) @ w
    rot, _ = engine.orientation(zw, y_bin)
    zo = engine.rotate(zw, rot) if rot is not None else zw
    from scipy import stats
    if stats.skew(zo @ engine.DIAGONAL_45) > engine.REFLECTION_TIE:
        zo = engine.rotate(zo, engine.MIRROR_135)
    return np.round(zo, engine.FRAME_DECIMALS)


@pytest.mark.parametrize("seed", [15, 18])
def test_near_duplicates_do_not_empty_the_alpha_shape(noisy_regression, seed):
    from instancespace.utils.alpha_shape import legacy_alpha_shape
    z, y_bin = noisy_regression["clouds"][seed], noisy_regression["y_bin"]
    z_inv, rec = engine.invariant_frame(z, y_bin)
    assert z_inv.shape == z.shape                                   # no instance removed
    # the alpha shape of every instance (no DBSCAN) has the area of the clean cloud, not 0
    unique = np.unique(z_inv, axis=0)
    assert legacy_alpha_shape(unique, 2.15).area == pytest.approx(14.70, abs=0.01)
    # positions closer than the tolerance no longer exist, and the record says so
    from scipy.spatial import cKDTree
    assert not cKDTree(unique).query_pairs(engine.NEAR_DUPLICATE_MERGE_TOLERANCE)
    merged = rec["near_duplicates"]
    assert merged["tolerance"] == engine.NEAR_DUPLICATE_MERGE_TOLERANCE
    assert merged["points_merged"] > 0 and merged["groups"] > 0


@pytest.mark.slow
def test_near_duplicates_space_footprint(noisy_regression):
    """The space footprint through InvariantTrace.build (DBSCAN, alpha shape,
    simplify, smoothing): the area of the clean cloud, 13.74."""
    z, y_bin = noisy_regression["clouds"][15], noisy_regression["y_bin"]
    z_inv, _ = engine.invariant_frame(z, y_bin)
    opts = InstanceSpaceOptions.from_dict(json.loads(json.dumps(engine.DEFAULT_OPTIONS)))
    stage = engine.InvariantTrace(z_inv, y_bin, np.zeros(len(z), int), np.ones(len(z), bool),
                                  [f"a{i}" for i in range(y_bin.shape[1])],
                                  opts.trace, opts.parallel, opts.general)
    space = stage.build(np.ones(len(z), bool))
    assert space.area == pytest.approx(13.74, abs=0.01)


def test_merge_touches_only_near_duplicates():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(60, 2))
    z[1] = z[0] + np.array([3e-7, -2e-7])        # a near-duplicate pair: merged
    z[2] = z[0] + np.array([-4e-7, 1e-7])        # ... a group of three
    z[3] = z[3]                                  # untouched
    z[4] = z[5]                                  # an identical pair: not a merge
    z[6] = z[7] + np.array([2e-6, 0.0])          # farther than the tolerance: not merged
    merged, rec = engine.merge_near_duplicates(z, 1e-6)
    assert merged.shape == z.shape
    assert rec == {"tolerance": 1e-6, "groups": 1, "positions_merged": 3, "points_merged": 3,
                   "max_shift": pytest.approx(rec["max_shift"], abs=0)}
    assert rec["max_shift"] < 1e-6
    assert np.array_equal(merged[0], merged[1]) and np.array_equal(merged[0], merged[2])
    np.testing.assert_array_equal(merged[0], z[:3].mean(axis=0))
    untouched = np.ones(len(z), bool)
    untouched[:3] = False
    np.testing.assert_array_equal(merged[untouched], z[untouched])


def test_frame_unchanged_without_near_duplicates(iris):
    """Clouds without distinct positions closer than the tolerance (iris has
    identical instances, which are not moved): the frame is bit-identical to the
    one before the merge existed, so counts, densities and purities are the same."""
    z_inv, rec = engine.invariant_frame(iris["z"], iris["y_bin"])
    assert rec["near_duplicates"]["points_merged"] == 0
    np.testing.assert_array_equal(z_inv, _old_frame(iris["z"], iris["y_bin"]))


# --------------------------------------------------------------------------- #
# reflection: statistical warning by bootstrap standard error
# --------------------------------------------------------------------------- #
def test_reflection_bootstrap_is_recorded_and_reproducible(iris):
    _, rec_a = engine.invariant_frame(iris["z"], iris["y_bin"])
    _, rec_b = engine.invariant_frame(iris["z"], iris["y_bin"])
    r = rec_a["reflection"]
    assert r["bootstrap"]["n_resamples"] == engine.REFLECTION_BOOTSTRAP_RESAMPLES
    assert r["bootstrap"]["seed"] == engine.REFLECTION_BOOTSTRAP_SEED
    assert r["bootstrap"]["se"] > 0
    assert r["bootstrap"]["ratio"] == pytest.approx(abs(r["value_before"]) / r["bootstrap"]["se"])
    assert 0 <= r["bootstrap"]["flip_fraction"] <= 1
    assert rec_a["reflection"] == rec_b["reflection"]
    # iris: skewness -0.44, about 2.4 standard errors from zero: no warning
    assert r["bootstrap"]["ratio"] > engine.REFLECTION_WARNING_RATIO
    assert rec_a["warning"] is None
    assert not r["tie"]


def test_reflection_warning_when_the_skewness_is_within_two_errors():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(300, 2))                       # no skewness in the population
    y_bin = rng.random((300, 4)) < np.linspace(0.2, 0.8, 300)[:, None]
    _, rec = engine.invariant_frame(z, y_bin)
    r = rec["reflection"]
    assert not r["tie"] and r["bootstrap"]["ratio"] < engine.REFLECTION_WARNING_RATIO
    assert "not statistically determined" in rec["warning"]
    assert r["bootstrap"]["flip_fraction"] > 0


def test_reflection_tie_guard_still_exact():
    """An exactly mirror-symmetric cloud: skewness 0, tie, no bootstrap warning text."""
    rng = np.random.default_rng(1)
    half = rng.normal(size=(100, 2))
    z = np.vstack([half, engine.rotate(half, engine.MIRROR_135)])
    y_bin = np.vstack([np.ones((100, 2), bool), np.zeros((100, 2), bool)])
    y_bin = np.vstack([y_bin[:100], y_bin[:100]])      # symmetric labels too
    _, rec = engine.invariant_frame(z, y_bin)
    assert rec["reflection"]["tie"] and not rec["reflection"]["applied"]
    assert "undetermined" in rec["warning"]
