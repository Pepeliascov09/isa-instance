"""Sensitivity of instancespace's legacy TRACE to the scale of the instance space.

An illustration, NOT a reproduction of MATILDA's run: the features of
reference/matilda/regression/metadata_matilda.csv (all 7,693 instances, the 7
features and 8 algorithms of the MATILDA regression page) go through
instancespace's PRELIM with the library defaults ("good" = NMAE <= 0.2,
absolute), are projected with the page's projection matrix, and the legacy
TRACE runs on z @ T.T for maps T with determinant 1 (diag(s, 1/s) and a shear).
A det-1 map keeps the area of every region, so a scale-free footprint method
would return the same areas, densities and purities under all of them.

Steps of the legacy TRACE that work in absolute units of z (instancespace 0.3.0):

- dbscan: the DBSCAN radius estimated from the product of the axis ranges
  (stages/trace.py:1437-1440) and the Euclidean distance compared with it
  (stages/trace.py:1465, 1499, 1517);
- alpha: the alpha shape drops Delaunay triangles whose circumradius is
  >= 1/2.15 (stages/trace.py:1314, utils/alpha_shape.py:520, 715);
- simplify: Douglas-Peucker tolerance 0.05 (stages/trace.py:1314);
- triangulate: the purity pruning splits the polygon by a Delaunay
  triangulation of its vertices (stages/trace.py:1319-1326);
- buffer: the smoothing buffer(0.01).buffer(-0.01) (data/model.py:429).

Each variant can run any of these steps in the metric of the untransformed
space (map the points back with T^-1, do the step, map the result with T), or
scale the absolute parameters by a factor (isotropic control). Everything else
(point-in-polygon counts, unions, contradiction removal, areas) always runs on
the transformed points.

Needs the .venv-isa:
    .venv-isa/bin/python scripts/trace_scale.py [--jobs 6] [--figure-algo grad_boost]
Writes reports/regression/trace_scale.csv and reports/regression/trace_scale.png.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.affinity import affine_transform
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import triangulate

from instancespace import InstanceSpace
from instancespace.data import metadata as is_metadata
from instancespace.data.model import Footprint, pointwise_covers
from instancespace.data.options import InstanceSpaceOptions
from instancespace.stages.prelim import PrelimStage
from instancespace.stages.preprocessing import PreprocessingStage
from instancespace.stages.trace import TraceStage
from instancespace.utils.alpha_shape import legacy_alpha_shape

ROOT = Path(__file__).resolve().parents[1]
REGRESSION = ROOT / "reference" / "matilda" / "regression"
METADATA = REGRESSION / "metadata_matilda.csv"
PROJECTION = REGRESSION / "matilda_output" / "instancespace-data" / "projection_matrix.csv"
OUTDIR = ROOT / "reports" / "regression"

FEATS = ["n1", "c2", "c5", "l1_a", "m5", "s1", "t2"]
ALGOS = ["adaboost", "bagging", "bayesian_ARD", "decision_tree", "grad_boost",
         "linear_svr", "nu_svr", "random_forest"]
STEPS = ("dbscan", "alpha", "simplify", "triangulate", "buffer")

# legacy TRACE's absolute parameters (see the module docstring)
ALPHA = 2.15
SIMPLIFY_TOL = 0.05
BUFFER = 0.01


def stretch(s):
    return np.diag([s, 1.0 / s])


def shear(k):
    return np.array([[1.0, k], [0.0, 1.0]])


# name -> (T, steps run in the untransformed metric, parameter scale)
VARIANTS = {
    "identity": (np.eye(2), (), 1.0),
    "stretch_s2": (stretch(2), (), 1.0),
    "stretch_s4": (stretch(4), (), 1.0),
    "shear_k1": (shear(1), (), 1.0),
    # isotropic control (det != 1): the parameters can follow a uniform scale
    "scale_c2": (2 * np.eye(2), (), 1.0),
    "scale_c2_params": (2 * np.eye(2), (), 2.0),
    "scale_c4": (4 * np.eye(2), (), 1.0),
    "scale_c4_params": (4 * np.eye(2), (), 4.0),
    # det-1 maps with every metric-dependent step in the untransformed metric
    "stretch_s2_metric_all": (stretch(2), STEPS, 1.0),
    "stretch_s4_metric_all": (stretch(4), STEPS, 1.0),
    "shear_k1_metric_all": (shear(1), STEPS, 1.0),
}
for _step in STEPS:
    VARIANTS[f"stretch_s4_metric_{_step}"] = (stretch(4), (_step,), 1.0)
    VARIANTS[f"shear_k1_metric_{_step}"] = (shear(1), (_step,), 1.0)


def _map(geom, m):
    """Apply the linear map m (2x2, column-vector convention) to a shapely geometry."""
    return affine_transform(geom, [m[0, 0], m[0, 1], m[1, 0], m[1, 1], 0.0, 0.0])


class MetricTrace(TraceStage):
    """Legacy TRACE on z = z0 @ t.T with chosen steps in the metric of z0."""

    def __init__(self, z, y_bin, p, beta, algo_labels, opts, t, metric_steps, param_scale):
        super().__init__(z, y_bin, p, beta, algo_labels, opts.trace, opts.parallel,
                         opts.general)
        self.t = np.asarray(t, dtype=float)
        self.t_inv = np.linalg.inv(self.t)
        self.metric_steps = set(metric_steps)
        self.alpha = ALPHA / param_scale
        self.simplify_tol = SIMPLIFY_TOL * param_scale
        self.buffer_dist = BUFFER * param_scale

    def _in_metric(self, step, geom, op):
        if step in self.metric_steps:
            return _map(op(_map(geom, self.t_inv)), self.t)
        return op(geom)

    def run_dbscan(self, y_bin, data):
        if "dbscan" in self.metric_steps:
            data = data @ self.t_inv.T
        return TraceStage.run_dbscan(y_bin, data)

    def fit_poly(self, polydata, y_bin):
        # same logic as TraceStage.fit_poly (stages/trace.py:1311-1328)
        if polydata.shape[0] < 3:
            return None
        if "alpha" in self.metric_steps:
            polygon = _map(legacy_alpha_shape(polydata @ self.t_inv.T, self.alpha), self.t)
        else:
            polygon = legacy_alpha_shape(polydata, self.alpha)
        polygon = self._in_metric("simplify", polygon, lambda g: g.simplify(self.simplify_tol))
        if not np.all(y_bin):
            if polygon.is_empty:
                return None
            if "triangulate" in self.metric_steps:
                tri = [_map(piece, self.t) for piece in triangulate(_map(polygon, self.t_inv))]
            else:
                tri = triangulate(polygon)
            for piece in tri:
                elements = np.sum(pointwise_covers(piece.convex_hull, self.z))
                good_elements = np.sum(pointwise_covers(piece.convex_hull, self.z[y_bin]))
                if elements == 0 or (good_elements / elements) < self.opts.purity:
                    polygon = polygon.difference(piece)
        return polygon

    def build(self, y_bin):
        # same logic as TraceStage.build (stages/trace.py:1100-1145), with the
        # smoothing of Footprint.from_polygon (data/model.py:429) done here
        unique_rows = np.unique(self.z[y_bin], axis=0)
        if unique_rows.shape[0] < 3:
            return self.throw()
        labels = self.run_dbscan(y_bin, unique_rows)
        body = None
        for i in range(1, int(np.max(labels)) + 1):
            aux = self.fit_poly(unique_rows[labels == i], y_bin)
            if aux is not None and not aux.is_empty:
                body = aux if body is None else body.union(aux)
        if body is None or body.is_empty:
            return self.throw()
        body = self._in_metric("buffer", body,
                               lambda g: g.buffer(self.buffer_dist).buffer(-self.buffer_dist))
        return Footprint.from_polygon(polygon=body, z=self.z, y_bin=y_bin, smoothen=False)


def load_inputs():
    """PRELIM (library defaults) on the 7 page features and 8 page algorithms."""
    from loguru import logger
    logger.remove()
    meta = is_metadata.from_csv_file(METADATA)
    opts = InstanceSpaceOptions.from_dict({
        "selvars": {"feats": [f"feature_{f}" for f in FEATS],
                    "algos": [f"algo_{a}" for a in ALGOS]},
        "trace": {"use_sim": False},
    })
    isp = InstanceSpace(meta, opts)
    isp.run_stage(PreprocessingStage)
    pre = isp.run_stage(PrelimStage)
    proj = pd.read_csv(PROJECTION, index_col=0)
    a = proj[FEATS].to_numpy(dtype=float)          # 2 x 7, rows Z_1 and Z_2
    z0 = np.asarray(pre.x, dtype=float) @ a.T
    p = TraceStage._experimental_portfolio_indices(np.asarray(pre.p), n_instances=len(z0),
                                                   n_algorithms=len(ALGOS))
    return {"z0": z0, "y_bin": np.asarray(pre.y_bin, dtype=bool), "p": p,
            "beta": np.asarray(pre.beta, dtype=bool), "opts": opts,
            "perf": {"max_perf": opts.perf.max_perf, "abs_perf": opts.perf.abs_perf,
                     "epsilon": opts.perf.epsilon}}


def run_variant(name, data):
    from loguru import logger
    logger.remove()
    t, steps, scale = VARIANTS[name]
    t0 = time.perf_counter()
    trace = MetricTrace(data["z0"] @ np.asarray(t).T, data["y_bin"], data["p"], data["beta"],
                        ALGOS, data["opts"], t, steps, scale)
    out = trace._trace_legacy()
    rows = []
    for algo, good, best in zip(ALGOS, out.good, out.best, strict=True):
        for kind, fp in (("good", good), ("best", best)):
            rows.append({
                "variant": name, "det": float(np.linalg.det(t)), "param_scale": scale,
                "metric_steps": "+".join(steps), "algorithm": algo, "footprint": kind,
                "area": fp.area, "area_norm": fp.area / out.space.area if out.space.area else 0.0,
                "density": fp.density,
                "density_norm": fp.density / out.space.density if out.space.density else 0.0,
                "purity": fp.purity, "elements": fp.elements, "space_area": out.space.area,
            })
    polygons = {algo: good.polygon for algo, good in zip(ALGOS, out.good, strict=True)}
    return name, pd.DataFrame(rows), polygons, out.space.polygon, time.perf_counter() - t0


def _plot(data, results, algo, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    good_color, other_color, fp_color = "#2a78d6", "#c9c8c2", "#eb6834"
    panels = [("identity", "Original"),
              ("stretch_s2", "Esticada: x vezes 2, y dividido por 2"),
              ("shear_k1", "Cisalhada: x + y no lugar de x")]
    idx = ALGOS.index(algo)
    good = data["y_bin"][:, idx]
    base = results["identity"][0]
    base_area = base.loc[(base.algorithm == algo) & (base.footprint == "good"), "area"].item()

    fig = plt.figure(figsize=(13, 8.6), facecolor=surface)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.62], hspace=0.42, wspace=0.12,
                            left=0.05, right=0.98, top=0.78, bottom=0.10)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
    order = [panels[0], panels[2], panels[1]]
    for ax, (name, title) in zip(axes, order):
        t = VARIANTS[name][0]
        z = data["z0"] @ np.asarray(t).T
        frame, polys = results[name][0], results[name][1]
        area = frame.loc[(frame.algorithm == algo) & (frame.footprint == "good"), "area"].item()
        ax.set_facecolor(surface)
        ax.scatter(z[~good, 0], z[~good, 1], s=3, color=other_color, linewidths=0, zorder=1)
        ax.scatter(z[good, 0], z[good, 1], s=3, color=good_color, linewidths=0, zorder=2)
        geom = polys[algo]
        if geom is not None and not geom.is_empty:
            parts = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
            for part in parts:
                xs, ys = part.exterior.xy
                ax.fill(xs, ys, facecolor=fp_color, alpha=0.18, edgecolor="none", zorder=3)
                ax.plot(xs, ys, color=fp_color, linewidth=1.6, zorder=4)
        ax.set_aspect("equal")
        ax.set_title(title, loc="left", fontsize=12, color=ink, pad=8)
        change = 100 * (area / base_area - 1)
        note = f"área da footprint = {area:.2f}" + ("" if name == "identity"
                                                    else f"  ({change:+.0f}% vs. original)")
        ax.text(0.02, 0.03, note, transform=ax.transAxes, fontsize=11.5, color=ink,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": surface, "edgecolor": muted,
                      "linewidth": 0.6}, zorder=5)
        ax.tick_params(colors=muted, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(muted)
            spine.set_linewidth(0.6)

    fig.text(0.05, 0.955, f"A área da footprint de \"{algo}\" muda quando só a escala dos eixos muda",
             fontsize=15, color=ink, weight="bold")
    fig.text(0.05, 0.915,
             "As três nuvens são os mesmos pontos. As transformações têm determinante 1: qualquer "
             "região fixa mantém a área.\nUm método que não dependesse da escala daria a mesma "
             "área nos três painéis. O TRACE usa distâncias fixas (raio, tolerâncias), por isso não dá.",
             fontsize=11, color=muted, va="top")
    fig.text(0.05, 0.845,
             "Ilustração com a matriz de projeção da página do MATILDA aplicada ao nosso PRELIM "
             "(7.693 instâncias). Não é uma reprodução da execução do MATILDA.",
             fontsize=10.5, color=ink, va="top",
             bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fdf0ea", "edgecolor": fp_color,
                   "linewidth": 0.8})
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=good_color, markersize=6,
                          label=f"instância \"good\" para {algo} (NMAE <= 0,2)"),
               plt.Line2D([], [], marker="o", linestyle="", color=other_color, markersize=6,
                          label="demais instâncias"),
               plt.Line2D([], [], color=fp_color, linewidth=2, label="footprint \"good\" (TRACE)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.05, 0.015), ncol=3,
               frameon=False, fontsize=10.5, labelcolor=ink)
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--figure-algo", default="grad_boost", choices=ALGOS)
    parser.add_argument("--only", nargs="*", default=None, help="subset of VARIANTS")
    parser.add_argument("--figure-only", action="store_true",
                        help="run only the variants of the figure and write only the PNG")
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    args = parser.parse_args(argv)
    names = (["identity", "stretch_s2", "shear_k1"] if args.figure_only
             else args.only or list(VARIANTS))
    data = load_inputs()
    print(f"good: {data['perf']} | instances {len(data['z0'])} | "
          f"share good per algorithm {dict(zip(ALGOS, data['y_bin'].mean(0).round(3)))}")
    results = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_variant, name, data) for name in names]
        for future in futures:
            name, frame, polys, space, secs = future.result()
            results[name] = (frame, polys, space)
            print(f"{name:32s} {secs:6.1f}s")
    args.outdir.mkdir(parents=True, exist_ok=True)
    if not args.figure_only:
        table = pd.concat([results[n][0] for n in names], ignore_index=True)
        table.to_csv(args.outdir / "trace_scale.csv", index=False)
    if all(n in results for n in ("identity", "stretch_s2", "shear_k1")):
        _plot(data, results, args.figure_algo, args.outdir / "trace_scale.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
