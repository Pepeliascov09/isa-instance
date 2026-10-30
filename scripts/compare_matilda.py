"""Comparison of instance spaces for the reproduction of Muñoz et al. (2018).

Two comparisons, on folders in the format of instancespace's save_to_csv (the
engine's runs and, when it arrives, MATILDA's output):

- stage by stage, MATILDA's output (reference/matilda/ml_classification/
  output/) against each engine run: PRELIM (algorithm_bin, beta_easy,
  portfolio), SIFTED (features), PILOT (orthogonal Procrustes of the
  coordinates and of the projection matrix, R^2), CLOISTER (area and
  Hausdorff distance of the bounds), PYTHIA (svm_table and agreement of the
  predictions) and TRACE (footprint table);
- any folder (runs and MATILDA) against the paper
  (paper_reference.json): features in PILOT, projection matrix up to rotation
  and reflection (orthogonal Procrustes, no scaling, on A), the isolated
  instance, R^2, footprints against Table 6, fraction of good instances and
  number of beta-hard instances.

Without MATILDA's output the default mode says so and exits with 0;
``--paper-only`` compares only the runs with the paper and ``--no-paper`` only
MATILDA with the runs (any MATILDA output in this format, e.g. the regression
page's instancespace-data.zip). Every number goes to ``--json`` when given.

    .venv-isa/bin/python scripts/compare_matilda.py [--matilda DIR] [--runs DIR ...]
                                                   [--paper-only | --no-paper] [--json OUT.json]

The stage comparison also separates PILOT from TRACE: the run's TRACE
(instancespace, the run's labels and options) is recomputed on MATILDA's
coordinates and on the run's preprocessed features times MATILDA's projection
matrix; a footprint difference that disappears there comes from PILOT.

Footprints are recomputed with instancespace's own TraceStage on the folder's
z and labels (observed y_bin and portfolio, or the PYTHIA predictions when the
run used trace.use_sim), which also gives the beta-easy footprint the library
does not save, and the normalization by the convex hull of z (the paper's
stated normalization) next to the library's (TRACE's own space footprint).
The recomputation is checked against footprint_performance.csv.

portfolio.csv is one-based in instancespace and in MATLAB; instancespace
writes portfolio_svm.csv zero-based (PYTHIA's selection0, -1 for none) and
MATLAB, by assumption until MATILDA's output arrives, one-based (0 for none).
A folder with pythia_selection.csv or an isaspace run_info.json is taken as
instancespace's.

Needs the .venv-isa (instancespace 0.3.0).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REF_DIR = ROOT / "reference" / "matilda" / "ml_classification"
DEFAULT_MATILDA = REF_DIR / "output"
DEFAULT_PAPER = REF_DIR / "paper_reference.json"
DEFAULT_METADATA = REF_DIR / "metadata.csv"
DEFAULT_RUNS = [ROOT / "runs" / n for n in
                ("mlc_library_defaults", "mlc_paper_options", "mlc_paper_faithful")]
OPTIONS_FILES = ("run_options.json", "options.json")


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
def _strip(name):
    name = str(name)
    for prefix in ("feature_", "algo_"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _bool(df):
    return df.apply(lambda s: s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"]))


class Space:
    """A folder in the save_to_csv format; missing files are None."""

    def __init__(self, folder, name=None):
        self.folder = Path(folder)
        self.name = name or self.folder.name
        self.coords = self._csv("coordinates.csv")
        if self.coords is None:
            raise FileNotFoundError(f"{self.folder}: no coordinates.csv")
        self.coords = self.coords[["z_1", "z_2"]].astype(float)
        self.proj = self._csv("projection_matrix.csv")
        self.x = self._csv("feature_process.csv")
        self.y = self._csv("algorithm_process.csv")
        self.y_bin = self._csv("algorithm_bin.csv", _bool)
        self.y_svm = self._csv("algorithm_svm.csv", _bool)
        beta = self._csv("beta_easy.csv", _bool)
        self.beta = None if beta is None else beta.iloc[:, 0]
        p = self._csv("portfolio.csv")
        self.portfolio = None if p is None else p.iloc[:, 0].astype(int)
        # portfolio.csv is one-based in both tools; instancespace writes
        # portfolio_svm.csv as PYTHIA's zero-based selection0 (-1: none),
        # MATLAB as one-based (0: none). Kept here zero-based.
        p = self._csv("portfolio_svm.csv")
        info = self.folder / "run_info.json"
        self.run_info = json.loads(info.read_text()) if info.is_file() else None
        self.is_instancespace = (self.folder / "pythia_selection.csv").is_file() or bool(
            self.run_info and str(self.run_info.get("generated_by", "")).startswith("isaspace"))
        self.portfolio_svm = (None if p is None else
                              p.iloc[:, 0].astype(int) - (0 if self.is_instancespace else 1))
        self.r2 = self._csv("pilot_r2.csv", index=False)
        self.fp_perf = self._csv("footprint_performance.csv")
        self.svm_table = self._csv("svm_table.csv")
        self.bounds = self._csv("bounds.csv")
        self.bounds_prunned = self._csv("bounds_prunned.csv")
        self.options, self.options_file = None, None
        for f in OPTIONS_FILES:
            if (self.folder / f).is_file():
                self.options, self.options_file = json.loads((self.folder / f).read_text()), f
                break

    def _csv(self, name, convert=None, index=True):
        path = self.folder / name
        if not path.is_file():
            return None
        if not index:
            return pd.read_csv(path)
        df = pd.read_csv(path, index_col=0, dtype={0: str})
        df.index = df.index.astype(str)
        df.columns = [_strip(c) for c in df.columns]
        return convert(df) if convert else df

    @property
    def algos(self):
        for df in (self.y_bin, self.y):
            if df is not None:
                return [str(a) for a in df.columns]
        return [] if self.fp_perf is None else [str(a) for a in self.fp_perf.index]

    @property
    def features(self):
        if self.proj is not None:
            return [str(c) for c in self.proj.columns]
        return [] if self.x is None else [str(c) for c in self.x.columns]

    def a_matrix(self):
        """A as features x 2 (Z = X A), from projection_matrix.csv (rows Z_{1}, Z_{2})."""
        return None if self.proj is None else self.proj.T.astype(float)

    def trace_options(self):
        from instancespace.data.options import InstanceSpaceOptions
        if self.options is None:
            return None
        try:
            return InstanceSpaceOptions.from_dict(self.options)
        except (ValueError, TypeError):
            return None


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #
def _angle(r):
    """Angle (degrees) and reflection flag of a 2x2 orthogonal matrix applied as x @ r."""
    reflection = bool(np.linalg.det(r) < 0)
    m = r @ np.diag([1, -1]) if reflection else r
    return float(np.degrees(np.arctan2(m[0, 1], m[0, 0]))), reflection


def align(src, dst):
    """src @ T ~ dst for T orthogonal (no scaling), similarity (orthogonal x
    scalar) and general linear; residuals in Frobenius norm."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    norm = float(np.linalg.norm(dst))
    r, _ = orthogonal_procrustes(src, dst)
    res = float(np.linalg.norm(src @ r - dst))
    angle, reflection = _angle(r)
    scale = float(np.trace((src @ r).T @ dst) / np.sum((src @ r) ** 2))
    res_s = float(np.linalg.norm(scale * src @ r - dst))
    m, *_ = np.linalg.lstsq(src, dst, rcond=None)
    res_l = float(np.linalg.norm(src @ m - dst))
    return {
        "orthogonal": {"matrix": r.tolist(), "angle_deg": angle, "reflection": reflection,
                       "residual": res, "relative_residual": res / norm,
                       "max_abs_diff": float(np.max(np.abs(src @ r - dst)))},
        "similarity": {"scale": scale, "residual": res_s, "relative_residual": res_s / norm},
        "linear": {"matrix": m.tolist(), "residual": res_l, "relative_residual": res_l / norm,
                   "singular_values": np.linalg.svd(m, compute_uv=False).tolist()},
    }


def _transform(kind, al):
    if kind == "orthogonal":
        return np.asarray(al["orthogonal"]["matrix"])
    if kind == "similarity":
        return al["similarity"]["scale"] * np.asarray(al["orthogonal"]["matrix"])
    return np.asarray(al["linear"]["matrix"])


def _polygon(df):
    from shapely.geometry import MultiPoint, Polygon
    if df is None or len(df) < 3:
        return None
    pts = df[["z_1", "z_2"]].to_numpy(float)
    poly = Polygon(pts)
    return poly if poly.is_valid and poly.area > 0 else MultiPoint(pts).convex_hull


def _polyshape(vertices):
    """Polygon of MATLAB polyshape vertices (MATILDA's footprint_*.csv): regions
    separated by NaN rows, solid boundaries clockwise, holes counter-clockwise.
    Checked against model.mat's trace areas on the regression page."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    rings, current = [], []
    for row in np.vstack([vertices, [np.nan, np.nan]]):
        if np.isnan(row).any():
            if len(current) >= 3:
                rings.append(np.array(current))
            current = []
        else:
            current.append(row)
    solids, holes = [], []
    for ring in rings:
        x, y = ring[:, 0], ring[:, 1]
        signed_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        (holes if signed_area > 0 else solids).append(Polygon(ring).buffer(0))
    if not solids:
        return None
    geom = unary_union(solids)
    return geom.difference(unary_union(holes)) if holes else geom


def _footprint_polygon(path):
    """Polygon of a footprint_*.csv written by save_to_csv (Part, Ring, Vertex)
    or by MATLAB (polyshape vertices)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if "Part" not in df.columns:
        return _polyshape(df[["z_1", "z_2"]].to_numpy(float)) if len(df) else None
    parts = []
    for _, part in df.groupby("Part", sort=True):
        ext = part[part["Ring"] == "exterior"][["z_1", "z_2"]].to_numpy(float)
        holes = [g[["z_1", "z_2"]].to_numpy(float)
                 for r, g in part[part["Ring"] != "exterior"].groupby("Ring")]
        if len(ext) >= 3:
            parts.append(Polygon(ext, holes).buffer(0))
    return unary_union(parts) if parts else None


def _move(geom, t):
    from shapely import affinity
    a, b, c, d = t[0, 0], t[1, 0], t[0, 1], t[1, 1]     # (x, y) @ t
    return affinity.affine_transform(geom, [a, b, c, d, 0, 0])


# --------------------------------------------------------------------------- #
# PILOT invariants and R^2
# --------------------------------------------------------------------------- #
def pilot_invariants(space):
    """Error of the PILOT problem with the least-squares B, C for this z, R^2
    per variable (squared correlation with the reconstruction) and topological
    preservation; all invariant to any invertible linear map of z."""
    if space.x is None or space.y is None:
        return None
    rows = space.coords.index
    x = space.x.reindex(rows).to_numpy(float)
    y = space.y.reindex(rows).to_numpy(float)
    z = space.coords.to_numpy(float)
    xbar = np.hstack([x, y])
    b, *_ = np.linalg.lstsq(z, xbar, rcond=None)
    xhat = z @ b
    r2 = [float(np.corrcoef(xbar[:, j], xhat[:, j])[0, 1] ** 2) for j in range(xbar.shape[1])]
    names = list(space.x.columns) + list(space.y.columns)
    return {
        "error": float(np.sum((xbar - xhat) ** 2)),
        "topological_preservation": float(pearsonr(pdist(x), pdist(z))[0]),
        "r2": dict(zip(names, r2)),
        "n_features": int(x.shape[1]),
    }


# --------------------------------------------------------------------------- #
# footprints
# --------------------------------------------------------------------------- #
def _hull(z):
    hull = ConvexHull(z)
    return {"area": float(hull.volume), "density": float(len(z) / hull.volume)}


def recompute_footprints(space, z=None, labels_from=None):
    """TRACE of instancespace on z (default: the folder's) with the folder's
    trace options and labels: good, best, beta-easy, beta-hard, normalized by
    TRACE's space footprint and by the convex hull of z. `labels_from`: another
    Space whose labels to use (same rows). None if the options are missing."""
    from instancespace.stages.trace import TraceStage
    src = labels_from or space
    opts = src.trace_options()
    if opts is None or src.y_bin is None or src.portfolio is None or src.beta is None:
        return None
    rows = space.coords.index
    zz = space.coords.to_numpy(float) if z is None else np.asarray(z, float)
    algos = src.algos
    if opts.trace.use_sim:
        if src.y_svm is None or src.portfolio_svm is None:
            return None
        y = src.y_svm.reindex(rows)[algos].to_numpy(bool)
        p0 = src.portfolio_svm.reindex(rows).to_numpy(int)
    else:
        y = src.y_bin.reindex(rows)[algos].to_numpy(bool)
        p0 = src.portfolio.reindex(rows).to_numpy(int) - 1
    beta = src.beta.reindex(rows).to_numpy(bool)
    stage = TraceStage(zz, y, p0, beta, algos, opts.trace, opts.parallel, opts.general)
    out = stage._trace()                                                  # noqa: SLF001
    easy = stage.build(beta)
    hull = _hull(zz)
    space_fp = {"area": float(out.space.area), "density": float(out.space.density)}

    def norm(fp):
        area, dens, pur = float(fp.area or 0), float(fp.density or 0), float(fp.purity or 0)
        return {
            "area": area, "density": dens, "purity": pur, "elements": int(fp.elements or 0),
            "by_trace_space": [area / space_fp["area"], dens / space_fp["density"], pur],
            "by_convex_hull": [area / hull["area"], dens / hull["density"], pur],
        }

    res = {
        "labels": "PYTHIA predictions (trace.use_sim)" if opts.trace.use_sim else "observed",
        "purity_threshold": float(opts.trace.purity),
        "trace_space": space_fp, "convex_hull": hull,
        "good": {a: norm(fp) for a, fp in zip(algos, out.good)},
        "best": {a: norm(fp) for a, fp in zip(algos, out.best)},
        "beta_easy": norm(easy), "beta_hard": norm(out.hard),
    }
    if z is None and space.fp_perf is not None:
        res["check_vs_footprint_performance_csv"] = _check_fp_perf(space.fp_perf, res)
    return res


def _check_fp_perf(fp_perf, res):
    """Max |difference| between the recomputed normalized values and the file
    (rounded to 3 decimals by instancespace)."""
    cols = {"good": ["Area_Good_Normalized", "Density_Good_Normalized", "Purity_Good"],
            "best": ["Area_Best_Normalized", "Density_Best_Normalized", "Purity_Best"]}
    diff = 0.0
    for kind, names in cols.items():
        for a, rec in res[kind].items():
            if a in fp_perf.index and all(c in fp_perf.columns for c in names):
                file_vals = fp_perf.loc[a, names].to_numpy(float)
                diff = max(diff, float(np.max(np.abs(np.round(rec["by_trace_space"], 3) - file_vals))))
    return diff


# --------------------------------------------------------------------------- #
# comparison with the paper
# --------------------------------------------------------------------------- #
class Paper:
    def __init__(self, path=DEFAULT_PAPER, metadata=DEFAULT_METADATA):
        self.ref = json.loads(Path(path).read_text())
        md = self.ref["metadata"]
        self.symbols = md["features"]["order_in_eq7"]
        self.feat_col = {s: _strip(c) for s, c in md["features"]["paper_to_column"].items()}
        self.algo_col = {s: _strip(c) for s, c in md["algorithms"]["paper_to_column"].items()}
        self.col_symbol = {**{v: k for k, v in self.feat_col.items()},
                           **{v: k for k, v in self.algo_col.items()}}
        self.a = pd.DataFrame(self.ref["pilot"]["projection"]["A"],
                              index=[self.feat_col[s] for s in self.symbols], columns=["z_1", "z_2"])
        self.metadata = Path(metadata)
        self._z = None

    def z(self):
        """Z = A^T f of Eq. (7) on the metadata with the Sect. 6.1 preprocessing."""
        if self._z is None:
            from isaspace.engine import preproc_paper_mlc2018
            meta = pd.read_csv(self.metadata)
            fcols = [c for c in meta.columns if c.startswith("feature_")]
            acols = [c for c in meta.columns if c.startswith("algo_")]
            feats = [_strip(c) for c in fcols]
            x, _, _ = preproc_paper_mlc2018(meta[fcols].to_numpy(), meta[acols].to_numpy(), feats)
            z = x @ self.a.reindex(feats).to_numpy()
            label_col = meta.columns[0]
            self._z = pd.DataFrame(z, index=meta[label_col].astype(str), columns=["z_1", "z_2"])
        return self._z


def compare_with_paper(space, paper, footprints=True):
    ref = paper.ref
    out = {"name": space.name}

    # features in PILOT
    feats = space.features
    expected = [paper.feat_col[s] for s in paper.symbols]
    out["features"] = {
        "n": len(feats),
        "missing": [paper.col_symbol.get(f, f) for f in expected if f not in feats],
        "extra": [f for f in feats if f not in expected],
    }

    # projection matrix up to rotation/reflection (A zero-filled on the paper's features)
    a = space.a_matrix()
    if a is not None:
        a10 = a.reindex(paper.a.index).fillna(0.0).to_numpy(float)
        al = align(a10, paper.a.to_numpy())
        out["projection"] = al
        iso = ref["isolated_instance"]
        label, near = iso["derived"]["label"], iso["derived"]["nearest_label"]
        if label in space.coords.index:
            z = space.coords.to_numpy(float)
            i = space.coords.index.get_loc(label)
            _, j = cKDTree(z).query(z[i], k=2)
            rec = {"label": label, "paper_z": iso["z"], "nearest_in_run": space.coords.index[j[1]],
                   "paper_nearest": near}
            for kind in ("orthogonal", "similarity", "linear"):
                t = _transform(kind, al)
                rec[f"z_{kind}"] = (z[i] @ t).tolist()
                rec[f"distance_{kind}"] = float(np.linalg.norm(z[i] @ t - np.array(iso["z"])))
            out["isolated_instance"] = rec

    # invariants and R^2
    inv = pilot_invariants(space)
    if inv is not None:
        r2_file = None
        if space.r2 is not None:
            r2_file = dict(zip(space.r2["variable"].astype(str), space.r2["r2"].astype(float)))
        r2 = r2_file or inv["r2"]
        paper_r2 = {**ref["pilot"]["r2"]["features"]["values"], **ref["pilot"]["r2"]["algorithms"]["values"]}
        rows = {}
        for sym, val in paper_r2.items():
            col = paper.feat_col.get(sym) or paper.algo_col.get(sym)
            rows[sym] = {"paper": val, "run": r2.get(col)}
        out["pilot"] = {
            "error_ls": inv["error"], "paper_error": ref["pilot"]["error"]["numerical_mean_30_runs"]["value"],
            "topological_preservation": inv["topological_preservation"],
            "paper_topological_preservation": ref["pilot"]["topological_preservation"]["value"],
            "r2_source": "pilot_r2.csv" if r2_file else "least squares on z",
            "max_r2_diff_file_vs_ls": (max(abs(r2_file[k] - inv["r2"][k]) for k in r2_file if k in inv["r2"])
                                       if r2_file else None),
        }
        vals = [v["run"] for v in rows.values() if v["run"] is not None]
        diffs = [abs(v["run"] - v["paper"]) for v in rows.values()
                 if v["run"] is not None and v["paper"] is not None]
        out["r2"] = {"values": rows, "median_run": float(np.median(list(r2.values()))) if r2 else None,
                     "median_run_paper_vars": float(np.median(vals)) if vals else None,
                     "paper_median": ref["pilot"]["r2"]["summary"]["median_all_20"],
                     "max_abs_diff": max(diffs) if diffs else None}

    # binary measures (the paper does not print them: reference = metadata.csv)
    if space.y_bin is not None:
        meta = pd.read_csv(paper.metadata)
        meta.index = meta.iloc[:, 0].astype(str)
        er = meta[[f"algo_{a}" for a in space.algos]].reindex(space.y_bin.index)
        good_md = (er.to_numpy() <= ref["performance"]["good_threshold"]["value"])
        out["binary"] = {
            "fraction_good": {paper.col_symbol.get(a, a): float(space.y_bin[a].mean()) for a in space.algos},
            "cells_differing_from_metadata_rule": int(np.sum(space.y_bin[space.algos].to_numpy() != good_md)),
            "n_beta_hard": None if space.beta is None else int((~space.beta).sum()),
            "n_instances": int(len(space.y_bin)),
        }

    # footprints against Table 6
    if footprints:
        fp = recompute_footprints(space)
        if fp is not None:
            out["footprints"] = _table6(fp, paper)
            out["footprints"]["check_vs_footprint_performance_csv"] = fp.get("check_vs_footprint_performance_csv")
        elif space.fp_perf is not None:
            out["footprints"] = {"note": "options not readable: footprint_performance.csv only",
                                 "good": {paper.col_symbol.get(a, a): space.fp_perf.loc[a].tolist()
                                          for a in space.fp_perf.index}}
    return out


def paper_projection_footprints(paper, labels_space):
    """instancespace's TRACE on the paper's own Z (Eq. 7 on the Sect. 6.1
    preprocessing), with the labels and trace options of `labels_space`:
    separates the TRACE algorithm from the projection."""
    z = paper.z().reindex(labels_space.coords.index)
    if z.isna().any().any():
        return None
    fp = recompute_footprints(labels_space, z=z.to_numpy(), labels_from=labels_space)
    if fp is None:
        return None
    return {"name": f"paper Z + TRACE ({labels_space.name} labels/options)", "footprints": _table6(fp, paper)}


def _table6(fp, paper):
    t6 = paper.ref["table6"]
    rows = {}
    for kind in ("good", "best"):
        for a, rec in fp[kind].items():
            sym = paper.col_symbol.get(a, a)
            rows[f"{kind}:{sym}"] = {"paper": t6[kind].get(sym),
                                     "by_trace_space": [100 * v for v in rec["by_trace_space"]],
                                     "by_convex_hull": [100 * v for v in rec["by_convex_hull"]]}
    for kind in ("beta_easy", "beta_hard"):
        rec = fp[kind]
        rows[kind] = {"paper": t6[kind], "by_trace_space": [100 * v for v in rec["by_trace_space"]],
                      "by_convex_hull": [100 * v for v in rec["by_convex_hull"]]}
    summary = {}
    for norm in ("by_trace_space", "by_convex_hull"):
        good = [(r["paper"][0], r[norm][0]) for k, r in rows.items() if k.startswith("good:") and r["paper"]]
        p, o = np.array(good).T
        best = [(r["paper"][0] > 0, r[norm][0] > 0) for k, r in rows.items() if k.startswith("best:") and r["paper"]]
        summary[norm] = {
            "good_area_mae_pp": float(np.mean(np.abs(o - p))),
            "good_area_spearman": float(spearmanr(p, o)[0]),
            "best_empty_agreement": int(sum(a == b for a, b in best)),
            "n_best": len(best),
        }
    return {"labels": fp["labels"], "purity_threshold": fp["purity_threshold"],
            "trace_space": fp["trace_space"], "convex_hull": fp["convex_hull"],
            "paper_normalization": paper.ref["trace"]["normalization"],
            "rows": rows, "summary": summary}


# --------------------------------------------------------------------------- #
# MATILDA against a run, stage by stage
# --------------------------------------------------------------------------- #
def _agreement(a, b):
    rows = a.index.intersection(b.index)
    cols = [c for c in a.columns if c in b.columns]
    eq = a.loc[rows, cols].to_numpy() == b.loc[rows, cols].to_numpy()
    return {"n_rows": int(len(rows)), "per_column": dict(zip(cols, eq.mean(axis=0).tolist())),
            "cells_differing": int((~eq).sum())}


def compare_stages(mat, run):
    out = {"matilda": mat.name, "run": run.name}
    rows = mat.coords.index.intersection(run.coords.index)
    out["instances"] = {"common": int(len(rows)), "only_matilda": int(len(mat.coords.index.difference(rows))),
                        "only_run": int(len(run.coords.index.difference(rows)))}

    # PRELIM
    pre = {}
    if mat.y_bin is not None and run.y_bin is not None:
        pre["algorithm_bin"] = _agreement(mat.y_bin, run.y_bin)
    if mat.beta is not None and run.beta is not None:
        pre["beta_easy_agreement"] = float((mat.beta.reindex(rows) == run.beta.reindex(rows)).mean())
    if mat.portfolio is not None and run.portfolio is not None:
        pre["portfolio_agreement"] = float((mat.portfolio.reindex(rows) == run.portfolio.reindex(rows)).mean())
    out["PRELIM"] = pre

    # SIFTED
    out["SIFTED"] = {"matilda": mat.features, "run": run.features,
                     "same_set": set(mat.features) == set(run.features),
                     "only_matilda": sorted(set(mat.features) - set(run.features)),
                     "only_run": sorted(set(run.features) - set(mat.features))}

    # PILOT: run coordinates mapped onto MATILDA's
    al = align(run.coords.loc[rows].to_numpy(), mat.coords.loc[rows].to_numpy())
    pilot = {"coordinates": al}
    am, ar = mat.a_matrix(), run.a_matrix()
    if am is not None and ar is not None:
        feats = sorted(set(am.index) | set(ar.index))
        a_run = ar.reindex(feats).fillna(0).to_numpy(float)
        a_mat = am.reindex(feats).fillna(0).to_numpy(float)
        pilot["projection_matrix"] = align(a_run, a_mat)
        pilot["projection_matrix"]["direct"] = {
            "max_abs_diff": float(np.max(np.abs(a_run - a_mat))),
            "relative_residual": float(np.linalg.norm(a_run - a_mat) / np.linalg.norm(a_mat))}
    im, ir = pilot_invariants(mat), pilot_invariants(run)
    if im and ir:
        pilot["error_ls"] = {"matilda": im["error"], "run": ir["error"]}
        pilot["topological_preservation"] = {"matilda": im["topological_preservation"],
                                             "run": ir["topological_preservation"]}
        common = [k for k in im["r2"] if k in ir["r2"]]
        pilot["r2"] = {k: {"matilda": im["r2"][k], "run": ir["r2"][k]} for k in common}
    out["PILOT"] = pilot

    # CLOISTER: bounds in MATILDA's frame after aligning the run
    clo = {}
    for name in ("bounds", "bounds_prunned"):
        pm, pr = _polygon(getattr(mat, name)), _polygon(getattr(run, name))
        if pm is None or pr is None:
            clo[name] = {"available": False}
            continue
        rec = {"area_matilda": float(pm.area), "area_run": float(pr.area)}
        for kind in ("orthogonal", "similarity"):
            moved = _move(pr, _transform(kind, al))
            rec[f"{kind}_area_run"] = float(moved.area)
            rec[f"{kind}_hausdorff"] = float(pm.exterior.hausdorff_distance(moved.exterior))
            rec[f"{kind}_iou"] = float(pm.intersection(moved).area / pm.union(moved).area)
        clo[name] = rec
    out["CLOISTER"] = clo

    # PYTHIA
    py = {}
    if mat.svm_table is not None and run.svm_table is not None:
        cols = [c for c in mat.svm_table.columns if c in run.svm_table.columns]
        algos = [a for a in mat.svm_table.index if a in run.svm_table.index]
        py["svm_table"] = {a: {c: {"matilda": _num(mat.svm_table.loc[a, c]),
                                   "run": _num(run.svm_table.loc[a, c])} for c in cols} for a in algos}
    if mat.y_svm is not None and run.y_svm is not None:
        py["algorithm_svm"] = _agreement(mat.y_svm, run.y_svm)
    if mat.portfolio_svm is not None and run.portfolio_svm is not None:
        py["portfolio_svm_agreement"] = float(
            (mat.portfolio_svm.reindex(rows) == run.portfolio_svm.reindex(rows)).mean())
    out["PYTHIA"] = py

    # TRACE
    tr = {}
    if mat.fp_perf is not None and run.fp_perf is not None:
        cols = [c for c in mat.fp_perf.columns if c in run.fp_perf.columns]
        algos = [a for a in mat.fp_perf.index if a in run.fp_perf.index]
        tr["footprint_performance"] = {a: {c: {"matilda": _num(mat.fp_perf.loc[a, c]),
                                               "run": _num(run.fp_perf.loc[a, c])} for c in cols}
                                       for a in algos}
    ious = {}
    for path in sorted(mat.folder.glob("footprint_*.csv")):
        other = run.folder / path.name
        if other.is_file() and path.name != "footprint_performance.csv":
            gm, gr = _footprint_polygon(path), _footprint_polygon(other)
            if gm is not None and gr is not None and not gm.is_empty:
                moved = _move(gr, _transform("orthogonal", al))
                ious[path.name] = float(gm.intersection(moved).area / gm.union(moved).area)
    tr["polygon_iou_orthogonal"] = ious or None
    out["TRACE"] = tr
    return out


def trace_isolation(mat, run):
    """The run's TRACE (labels and trace options of the run) on three z: the
    run's own, MATILDA's coordinates, and the run's feature_process times
    MATILDA's projection matrix. Normalized values (by TRACE's space footprint)
    per algorithm next to MATILDA's footprint_performance.csv."""
    if mat.fp_perf is None or run.trace_options() is None:
        return None
    rows = run.coords.index
    zs = {"run_z": None}
    if mat.coords.index.equals(rows) or set(rows) <= set(mat.coords.index):
        zs["matilda_coordinates"] = mat.coords.reindex(rows).to_numpy(float)
    am = mat.a_matrix()
    if am is not None and run.x is not None and all(f in run.x.columns for f in am.index):
        zs["run_x_times_matilda_a"] = run.x.reindex(rows)[list(am.index)].to_numpy(float) @ am.to_numpy(float)
    cols = {"good": ["Area_Good_Normalized", "Density_Good_Normalized", "Purity_Good"],
            "best": ["Area_Best_Normalized", "Density_Best_Normalized", "Purity_Best"]}
    out = {}
    for name, z in zs.items():
        fp = recompute_footprints(run, z=z)
        if fp is None:
            continue
        rec = {}
        for kind, names in cols.items():
            for a, vals in fp[kind].items():
                if a not in mat.fp_perf.index:
                    continue
                ours = np.round(vals["by_trace_space"], 3)
                theirs = mat.fp_perf.loc[a, names].to_numpy(float)
                rec[f"{kind}:{a}"] = {"run": ours.tolist(), "matilda": theirs.tolist(),
                                      "max_abs_diff": float(np.max(np.abs(ours - theirs)))}
        out[name] = {"trace_space": fp["trace_space"], "footprints": rec,
                     "max_abs_diff": max(v["max_abs_diff"] for v in rec.values())}
    return out


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


# --------------------------------------------------------------------------- #
# printing
# --------------------------------------------------------------------------- #
def _f(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, (list, tuple)):
        return "/".join(_f(x, 1) for x in v)
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def print_paper(results, paper):
    names = [r["name"] for r in results]
    print("\n## Comparison with the paper\n")
    print("| quantity | paper | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))

    def row(label, paper_val, get):
        vals = []
        for r in results:
            try:
                vals.append(_f(get(r)))
            except (KeyError, TypeError):
                vals.append("-")
        print(f"| {label} | {_f(paper_val)} | " + " | ".join(vals) + " |")

    row("features in PILOT", 10, lambda r: r["features"]["n"])
    row("missing features", "-", lambda r: ", ".join(r["features"]["missing"]) or "none")
    row("A: orthogonal Procrustes residual (relative)", 0.0,
        lambda r: r["projection"]["orthogonal"]["relative_residual"])
    row("A: rotation angle (deg)", "-", lambda r: r["projection"]["orthogonal"]["angle_deg"])
    row("A: reflection", "-", lambda r: r["projection"]["orthogonal"]["reflection"])
    row("A: similarity scale", 1.0, lambda r: r["projection"]["similarity"]["scale"])
    row("A: similarity residual (relative)", 0.0, lambda r: r["projection"]["similarity"]["relative_residual"])
    row("A: linear-map residual (relative)", 0.0, lambda r: r["projection"]["linear"]["relative_residual"])
    row("A: singular values of the linear map", "-",
        lambda r: "/".join(f"{s:.3f}" for s in r["projection"]["linear"]["singular_values"]))
    iso = paper.ref["isolated_instance"]
    row(f"{iso['derived']['label']} z (orthogonal)", "/".join(map(str, iso["z"])),
        lambda r: "/".join(f"{v:.3f}" for v in r["isolated_instance"]["z_orthogonal"]))
    row(f"{iso['derived']['label']} z (linear map)", "/".join(map(str, iso["z"])),
        lambda r: "/".join(f"{v:.3f}" for v in r["isolated_instance"]["z_linear"]))
    row(f"nearest to {iso['derived']['label']}", iso["derived"]["nearest_label"],
        lambda r: r["isolated_instance"]["nearest_in_run"])
    row("PILOT error (least-squares B, C)", paper.ref["pilot"]["error"]["numerical_mean_30_runs"]["value"],
        lambda r: r["pilot"]["error_ls"])
    row("topological preservation", paper.ref["pilot"]["topological_preservation"]["value"],
        lambda r: r["pilot"]["topological_preservation"])
    for sym in paper.ref["pilot"]["r2"]["features"]["values"]:
        row(f"R2 {sym}", paper.ref["pilot"]["r2"]["features"]["values"][sym],
            lambda r, s=sym: r["r2"]["values"][s]["run"])
    for sym in paper.ref["pilot"]["r2"]["algorithms"]["values"]:
        row(f"R2 {sym}", paper.ref["pilot"]["r2"]["algorithms"]["values"][sym],
            lambda r, s=sym: r["r2"]["values"][s]["run"])
    row("R2 median (20 variables)", paper.ref["pilot"]["r2"]["summary"]["median_all_20"],
        lambda r: r["r2"]["median_run"])
    row("R2 max |diff| vs paper", 0.0, lambda r: r["r2"]["max_abs_diff"])
    for sym in paper.algo_col:
        row(f"fraction good {sym}", "-", lambda r, s=sym: r["binary"]["fraction_good"][s])
    row("beta-hard instances", "-", lambda r: r["binary"]["n_beta_hard"])
    row("y_bin cells != (ER <= 0.2)", 0, lambda r: r["binary"]["cells_differing_from_metadata_rule"])

    print("\n### Footprints (area % / density % / purity %), Table 6\n")
    print("normalized by TRACE's space footprint (instancespace) | by the convex hull of z (paper's text)\n")
    keys = list(results[0].get("footprints", {}).get("rows", {}))
    print("| footprint | Table 6 | " + " | ".join(f"{n} (space) | {n} (hull)" for n in names) + " |")
    print("|---|---|" + "---|---|" * len(names))
    for k in keys:
        cells = []
        for r in results:
            rec = r.get("footprints", {}).get("rows", {}).get(k)
            cells += [_f(rec["by_trace_space"]), _f(rec["by_convex_hull"])] if rec else ["-", "-"]
        p = results[0]["footprints"]["rows"][k]["paper"]
        print(f"| {k} | {_f(p)} | " + " | ".join(cells) + " |")
    print()
    for r in results:
        fp = r.get("footprints")
        if not fp or "summary" not in fp:
            continue
        s = fp["summary"]
        print(f"- {r['name']}: labels {fp['labels']}, purity {fp['purity_threshold']}; TRACE space area "
              f"{fp['trace_space']['area']:.3f}, convex hull area {fp['convex_hull']['area']:.3f} "
              f"(paper {fp['paper_normalization']['area']}); good area MAE "
              f"{s['by_trace_space']['good_area_mae_pp']:.1f} pp (space) / "
              f"{s['by_convex_hull']['good_area_mae_pp']:.1f} pp (hull), Spearman "
              f"{s['by_trace_space']['good_area_spearman']:.2f}; empty/non-empty best as in the paper "
              f"{s['by_trace_space']['best_empty_agreement']}/{s['by_trace_space']['n_best']}; "
              f"recomputation vs footprint_performance.csv max |diff| "
              f"{_f(fp.get('check_vs_footprint_performance_csv'))}")


def print_stages(res):
    print(f"\n## {res['matilda']} vs {res['run']}\n")
    print(f"- instances: {res['instances']}")
    pre = res["PRELIM"]
    if "algorithm_bin" in pre:
        print(f"- PRELIM algorithm_bin: {pre['algorithm_bin']['cells_differing']} cells differ; "
              f"per algorithm {_rounded(pre['algorithm_bin']['per_column'])}")
    for k in ("beta_easy_agreement", "portfolio_agreement"):
        if k in pre:
            print(f"- PRELIM {k}: {pre[k]:.3f}")
    s = res["SIFTED"]
    print(f"- SIFTED same features: {s['same_set']} (only MATILDA {s['only_matilda']}, only run {s['only_run']})")
    p = res["PILOT"]["coordinates"]
    print(f"- PILOT coordinates: orthogonal residual {p['orthogonal']['relative_residual']:.4f} "
          f"(angle {p['orthogonal']['angle_deg']:.1f}, reflection {p['orthogonal']['reflection']}); "
          f"similarity scale {p['similarity']['scale']:.4f}, residual {p['similarity']['relative_residual']:.4f}; "
          f"linear residual {p['linear']['relative_residual']:.4f}")
    if "projection_matrix" in res["PILOT"]:
        q = res["PILOT"]["projection_matrix"]
        print(f"- PILOT projection matrix: direct relative residual {q['direct']['relative_residual']:.4f} "
              f"(max |diff| {q['direct']['max_abs_diff']:.4f}); orthogonal residual "
              f"{q['orthogonal']['relative_residual']:.4f} (angle {q['orthogonal']['angle_deg']:.1f}, "
              f"reflection {q['orthogonal']['reflection']}); linear residual "
              f"{q['linear']['relative_residual']:.4f}, singular values "
              f"{'/'.join(f'{v:.3f}' for v in q['linear']['singular_values'])}")
    for k in ("error_ls", "topological_preservation"):
        if k in res["PILOT"]:
            print(f"- PILOT {k}: {_rounded(res['PILOT'][k])}")
    if "r2" in res["PILOT"]:
        d = max(abs(v["matilda"] - v["run"]) for v in res["PILOT"]["r2"].values())
        print(f"- PILOT R2 max |diff|: {d:.4f}")
    for name, rec in res["CLOISTER"].items():
        print(f"- CLOISTER {name}: {_rounded(rec)}")
    py = res["PYTHIA"]
    if "svm_table" in py:
        for a, cols in py["svm_table"].items():
            print(f"- PYTHIA svm_table {a}: " + ", ".join(
                f"{c} {v['matilda']}/{v['run']}" for c, v in cols.items()))
    if "algorithm_svm" in py:
        print(f"- PYTHIA algorithm_svm: {py['algorithm_svm']['cells_differing']} cells differ")
    if "portfolio_svm_agreement" in py:
        print(f"- PYTHIA portfolio_svm agreement: {py['portfolio_svm_agreement']:.3f}")
    tr = res["TRACE"]
    for a, cols in tr.get("footprint_performance", {}).items():
        print(f"- TRACE {a}: " + ", ".join(f"{c} {v['matilda']}/{v['run']}" for c, v in cols.items()))
    if tr.get("polygon_iou_orthogonal"):
        print(f"- TRACE polygon IoU after orthogonal alignment: {_rounded(tr['polygon_iou_orthogonal'])}")
    for name, rec in (res.get("TRACE_isolation") or {}).items():
        print(f"- TRACE of the run on {name}: max |diff| vs MATILDA {rec['max_abs_diff']:.3f}; "
              f"space area {rec['trace_space']['area']:.3f}")
        for k, v in rec["footprints"].items():
            print(f"    {k}: run {v['run']} MATILDA {v['matilda']}")


def _rounded(d):
    if isinstance(d, dict):
        return {k: _rounded(v) for k, v in d.items()}
    return round(d, 4) if isinstance(d, float) else d


# --------------------------------------------------------------------------- #
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--matilda", default=str(DEFAULT_MATILDA))
    parser.add_argument("--runs", nargs="+", default=[str(p) for p in DEFAULT_RUNS])
    parser.add_argument("--paper", default=str(DEFAULT_PAPER))
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    parser.add_argument("--paper-only", action="store_true",
                        help="compare only the runs with the paper (no MATILDA output needed)")
    parser.add_argument("--no-paper", action="store_true",
                        help="compare only MATILDA with the runs (another problem than the paper's)")
    parser.add_argument("--paper-projection-labels", default=str(DEFAULT_RUNS[-1]),
                        help="run whose labels and trace options are used for instancespace's "
                             "TRACE on the paper's Z (diagnostic column; 'none' to skip)")
    parser.add_argument("--json", default=None, help="write every number to this file")
    args = parser.parse_args(argv)
    from loguru import logger
    logger.remove()                       # TRACE logs every footprint
    logger.add(sys.stderr, level="WARNING")

    paper = None if args.no_paper else Paper(args.paper, args.metadata)
    runs = [Space(p) for p in args.runs]
    report = {"paper": {}, "stages": []}
    if not args.paper_only:
        mdir = Path(args.matilda)
        if not mdir.is_dir() or not (mdir / "coordinates.csv").is_file():
            print(f"MATILDA output not found in {mdir} (no coordinates.csv); nothing to compare yet. "
                  "Use --paper-only to compare the runs with the paper.")
            return 0
        mat = Space(mdir, "MATILDA")
        for run in runs:
            res = compare_stages(mat, run)
            res["TRACE_isolation"] = trace_isolation(mat, run)
            report["stages"].append(res)
            print_stages(res)
        runs = [mat] + runs
        if args.no_paper:
            if args.json:
                Path(args.json).write_text(json.dumps(report, indent=2, default=float))
            return 0
    results = [compare_with_paper(s, paper) for s in runs]
    report["paper"] = {r["name"]: r for r in results}
    labels = Path(args.paper_projection_labels)
    if args.paper_projection_labels != "none" and (labels / "coordinates.csv").is_file():
        extra = paper_projection_footprints(paper, Space(labels))
        if extra is not None:
            results.append(extra)
            report["paper_projection"] = extra
    print_paper(results, paper)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
