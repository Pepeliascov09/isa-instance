"""Reproduction of Muñoz, Villanova, Baatar & Smith-Miles (2018), Mach Learn
107:109-147, on reference/matilda/ml_classification/.

Fast tests: the paper's own projection (Eq. 7 on the Sect. 6.1
preprocessing, isaspace.engine.preproc_paper_mlc2018) on metadata.csv
reproduces the published numbers, which pins the data and the preprocessing.

Slow tests: the closest run to the paper, mlc_paper_faithful of
scripts/run_mlc2018.py (paper options with an instancespace equivalent plus
--preproc paper-mlc2018), run in a temporary folder; the values found on
2026-10-26 are fixed with the tolerances observed. The PILOT solution is only
defined up to an invertible linear map of z (A -> M A, B -> B M^-1 leaves the
error unchanged), so the invariants (R^2, error) must match the paper, while
the matrix matches it up to a linear map, not up to a rotation.

Needs the .venv-isa (imports instancespace through isaspace.engine).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

engine = pytest.importorskip("isaspace.engine")
import compare_matilda as cm  # noqa: E402
import run_mlc2018  # noqa: E402

from isaspace.ui.loader_is import load_is_output  # noqa: E402

REF = ROOT / "reference" / "matilda" / "ml_classification"
PAPER = json.loads((REF / "paper_reference.json").read_text())
META = pd.read_csv(REF / "metadata.csv")
FEATS = [c for c in META.columns if c.startswith("feature_")]
ALGOS = [c for c in META.columns if c.startswith("algo_")]
A = np.array(PAPER["pilot"]["projection"]["A"])
SYMBOL = {cm._strip(c): s for s, c in {**PAPER["metadata"]["features"]["paper_to_column"],
                                         **PAPER["metadata"]["algorithms"]["paper_to_column"]}.items()}
PAPER_R2 = {**PAPER["pilot"]["r2"]["features"]["values"], **PAPER["pilot"]["r2"]["algorithms"]["values"]}
R2_TOL = 0.0015          # published R^2 have 3 decimals; observed max |diff| 0.0006 (paper Z), 0.0005 (run)


def _paper_space():
    x, y, _ = engine.preproc_paper_mlc2018(META[FEATS].to_numpy(), META[ALGOS].to_numpy(),
                                           [cm._strip(c) for c in FEATS])
    return x, y, x @ A


def _ls_r2(z, xbar):
    b, *_ = np.linalg.lstsq(z, xbar, rcond=None)
    xhat = z @ b
    r2 = [np.corrcoef(xbar[:, j], xhat[:, j])[0, 1] ** 2 for j in range(xbar.shape[1])]
    return np.array(r2), float(np.sum((xbar - xhat) ** 2))


# --------------------------------------------------------------------------- #
# the paper's projection on the metadata (no ISA run)
# --------------------------------------------------------------------------- #
def test_metadata_columns_are_the_papers_ten_features_in_eq7_order():
    order = PAPER["metadata"]["features"]["order_in_eq7"]
    cols = PAPER["metadata"]["features"]["paper_to_column"]
    assert FEATS == [cols[s] for s in order]
    assert len(META) == 235 and not META.isna().any().any()


def test_paper_projection_reproduces_published_r2_error_and_topology():
    x, y, z = _paper_space()
    r2, error = _ls_r2(z, np.hstack([x, y]))
    names = [cm._strip(c) for c in FEATS + ALGOS]
    for name, value in zip(names, r2):
        if PAPER_R2[SYMBOL[name]] is not None:
            assert value == pytest.approx(PAPER_R2[SYMBOL[name]], abs=R2_TOL), name
    assert np.median(r2) == pytest.approx(0.650, abs=5e-4)
    assert r2[names.index("Nonlinearity_Nearest_Neighbor_Classifier_N4")] == pytest.approx(0.515, abs=1e-3)
    assert error == pytest.approx(1865.8, abs=0.2)                       # 1865.73
    assert pearsonr(pdist(x), pdist(z))[0] == pytest.approx(0.8026, abs=2e-4)   # 0.8025


def test_paper_projection_places_the_isolated_instance():
    _, _, z = _paper_space()
    labels = META.iloc[:, 0].astype(str).tolist()
    iso = PAPER["isolated_instance"]
    i = labels.index(iso["derived"]["label"])
    _, j = cKDTree(z).query(z[i], k=2)
    assert z[i] == pytest.approx(iso["z"], abs=3e-3)                    # [0.745, 2.831]
    assert labels[j[1]] == iso["derived"]["nearest_label"]
    assert z[j[1]] == pytest.approx(iso["nearest_z"], abs=2e-3)         # [0.937, 2.281]
    er = META[ALGOS].to_numpy()
    assert [a for a, v in zip(ALGOS, er[i]) if v <= 0.2] == ["algo_J48"]
    assert (er[j[1]] > 0.2).all()


def test_preproc_paper_mlc2018_needs_the_papers_features():
    x = META[FEATS].to_numpy()
    y = META[ALGOS].to_numpy()
    feats = [cm._strip(c) for c in FEATS]
    with pytest.raises(ValueError, match="exactly the features"):
        engine.preproc_paper_mlc2018(x[:, :9], y, feats[:9])
    bad = x.copy()
    bad[0, 1] = -0.1
    with pytest.raises(ValueError, match="negative"):
        engine.preproc_paper_mlc2018(bad, y, feats)
    xp, yp, rec = engine.preproc_paper_mlc2018(x, y, feats)
    assert np.allclose(xp.mean(axis=0), 0) and np.allclose(xp.std(axis=0, ddof=1), 1)
    assert rec["features"]["Collective_Feature_Efficiency_F4"]["max"] > 1     # float32 residue
    assert np.isfinite(xp).all() and np.isfinite(yp).all()


def test_run_configurations_change_one_option_per_ablation_step():
    prev = run_mlc2018.CONFIGS["mlc_library_defaults"]
    for _, cfg in run_mlc2018.ABLATION:
        changed = [(g, k) for g in set(prev["options"]) | set(cfg["options"])
                   for k in set(prev["options"].get(g, {})) | set(cfg["options"].get(g, {}))
                   if prev["options"].get(g, {}).get(k) != cfg["options"].get(g, {}).get(k)]
        assert len(changed) + (prev["preproc"] != cfg["preproc"]) in (1, 2)   # preproc also sets auto
        prev = cfg
    assert prev["preproc"] == "paper-mlc2018"


# --------------------------------------------------------------------------- #
# the closest run: mlc_paper_faithful
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def faithful(tmp_path_factory):
    out = tmp_path_factory.mktemp("mlc2018") / "mlc_paper_faithful"
    run_mlc2018.run_engine(out, run_mlc2018.CONFIGS["mlc_paper_faithful"])
    return out


@pytest.fixture(scope="module")
def compared(faithful):
    return cm.compare_with_paper(cm.Space(faithful), cm.Paper())


@pytest.mark.slow
def test_faithful_run_records_the_mode(faithful):
    info = json.loads((faithful / "run_info.json").read_text())
    opts = json.loads((faithful / "run_options.json").read_text())
    assert info["preproc"]["mode"] == "paper-mlc2018" and info["preproc"]["zscore_ddof"] == 1
    assert info["upstream_compat"]["identical_to"] is None
    assert opts["auto"]["preproc"] is False and opts["sifted"]["flag"] is False
    assert (opts["perf"]["max_perf"], opts["perf"]["abs_perf"], opts["perf"]["epsilon"]) == (False, True, 0.2)
    assert (opts["trace"]["use_sim"], opts["trace"]["purity"], opts["pilot"]["n_tries"]) == (False, 0.75, 30)
    assert info["orientation"]["applied"] is False and info["trace_robustness"]["jitter_applied"] is False
    report = pd.read_csv(faithful / "sifted_report.csv")
    assert (report["status"] == "kept").sum() == 10
    assert load_is_output(faithful).n == 235


@pytest.mark.slow
def test_faithful_run_is_deterministic(faithful, tmp_path):
    run_mlc2018.run_engine(tmp_path / "again", run_mlc2018.CONFIGS["mlc_paper_faithful"])
    assert run_mlc2018.differing_files(faithful, tmp_path / "again") == []


@pytest.mark.slow
def test_faithful_binary_measures_follow_eq1(faithful):
    s = cm.Space(faithful)
    good = META[ALGOS].to_numpy() <= 0.2
    assert (s.y_bin.reindex(META.iloc[:, 0].astype(str)).to_numpy() == good).all()
    assert int((~s.beta).sum()) == 70                       # >= 5 of 10 algorithms with ER > 0.2


@pytest.mark.slow
def test_faithful_pilot_invariants_match_the_paper(compared):
    assert compared["features"]["n"] == 10 and compared["features"]["missing"] == []
    for sym, rec in compared["r2"]["values"].items():
        if rec["paper"] is not None:
            assert rec["run"] == pytest.approx(rec["paper"], abs=R2_TOL), sym
    assert compared["r2"]["values"]["N4"]["run"] == pytest.approx(0.515, abs=1e-3)
    assert compared["pilot"]["error_ls"] == pytest.approx(1865.8, abs=0.2)         # 1865.73
    # same optimum, another linear map of it: higher topological preservation
    assert compared["pilot"]["topological_preservation"] == pytest.approx(0.8099, abs=1e-3)
    assert compared["pilot"]["topological_preservation"] > 0.8026


@pytest.mark.slow
def test_faithful_projection_is_the_papers_up_to_a_linear_map(compared):
    p = compared["projection"]
    assert p["linear"]["relative_residual"] < 0.005                  # 0.0012: A rounded to 3 decimals
    assert p["linear"]["singular_values"] == pytest.approx([0.769, 0.605], abs=0.01)
    assert p["orthogonal"]["relative_residual"] == pytest.approx(0.437, abs=0.01)
    assert p["orthogonal"]["reflection"] is True
    assert p["similarity"]["scale"] == pytest.approx(0.702, abs=0.01)
    iso = compared["isolated_instance"]
    assert iso["nearest_in_run"] == "heart_va_no_Nas"
    assert iso["z_linear"] == pytest.approx([0.744, 2.833], abs=5e-3)
    assert iso["distance_orthogonal"] == pytest.approx(1.105, abs=0.01)


# footprint_performance.csv of the run (rounded to 3 decimals by instancespace):
# area_n, density_n, purity of the good footprints, normalized by TRACE's space
GOOD = {
    "NB": (0.596, 0.924, 0.835), "LDA": (0.598, 1.123, 0.865), "QDA": (0.216, 1.052, 0.844),
    "CART": (0.663, 1.044, 0.956), "J48": (0.650, 1.064, 0.942), "KNN": (0.640, 1.002, 0.976),
    "L_SVM": (0.664, 1.073, 0.957), "poly_SVM": (0.523, 1.013, 0.876), "RBF_SVM": (0.651, 0.985, 0.984),
    "RandF": (0.673, 1.111, 0.899),
}
EMPTY_BEST = {"QDA", "CART", "poly_SVM"}


@pytest.mark.slow
def test_faithful_footprints(faithful, compared):
    fp = pd.read_csv(faithful / "footprint_performance.csv", index_col=0)
    for algo, values in GOOD.items():
        got = fp.loc[algo, ["Area_Good_Normalized", "Density_Good_Normalized", "Purity_Good"]]
        assert got.to_numpy(float) == pytest.approx(values, abs=1e-3), algo
    assert {a for a in fp.index if fp.loc[a, "Area_Best_Normalized"] == 0} == EMPTY_BEST
    # as in Table 6: QDA has the smallest good footprint; QDA and poly-SVM have no best footprint
    assert fp["Area_Good_Normalized"].idxmin() == "QDA"
    info = json.loads((faithful / "run_info.json").read_text())
    hard = info["special_footprints"]["hard"]
    assert (hard["normalized_area"], hard["purity"]) == pytest.approx((0.228, 0.896), abs=2e-3)
    rows = compared["footprints"]["rows"]
    assert rows["beta_easy"]["by_trace_space"] == pytest.approx([65.3, 105.2, 94.1], abs=0.1)
    assert compared["footprints"]["check_vs_footprint_performance_csv"] <= 1e-3
    assert compared["footprints"]["convex_hull"]["area"] == pytest.approx(32.09, abs=0.05)
