"""Whitening before TRACE: are the footprints invariant to linear maps of the space?

Experiment only (the engine's default is unchanged), in the setting of
scripts/trace_scale.py: 7,693 instances of metadata_matilda.csv, our PRELIM,
the MATILDA page's projection matrix, "good" = NMAE <= 0.2 (instancespace's
default), legacy TRACE with purity 0.55. For each map T the coordinates
z0 @ T.T are

1. centred and whitened: z_w = (z - mean) @ C^-1/2, C the covariance (ddof 1),
   C^-1/2 symmetric, so the covariance of z_w is the identity;
2. oriented with the engine's standard orientation (isaspace.engine.orientation:
   the centroid of the instances where most algorithms are bad goes to 135
   degrees; proper rotation, no reflection).

For any invertible T, (T C T')^-1/2 T C^1/2 is orthogonal: whitening removes T
up to a rotation (det T > 0) or a reflection (det T < 0), and the orientation
removes the rotation only. Maps: identity, diag(2, 1/2), diag(4, 1/4), the
shear [[1, 1], [0, 1]] and the reflection diag(1, -1). The current
configuration (no whitening) runs on identity, diag(2, 1/2) and the shear for
comparison.

    .venv-isa/bin/python scripts/trace_whitened.py [--jobs 6] [--figure-algo grad_boost]
Writes reports/regression/trace_whitened.csv and reports/regression/trace_whitened.png.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import MultiPolygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import trace_scale as ts  # noqa: E402

from isaspace.engine import orientation, rotate  # noqa: E402

OUTDIR = ROOT / "reports" / "regression"
MAPS = {
    "identity": np.eye(2),
    "stretch_s2": ts.stretch(2),
    "stretch_s4": ts.stretch(4),
    "shear_k1": ts.shear(1),
    "reflection": np.diag([1.0, -1.0]),
}
CURRENT = ("identity", "stretch_s2", "shear_k1")


def whiten(z):
    """Centred z times the symmetric inverse square root of its covariance."""
    zc = z - z.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov(zc, rowvar=False))
    return zc @ (vecs @ np.diag(vals ** -0.5) @ vecs.T)


def normalized(z, y_bin):
    zw = whiten(z)
    rot, info = orientation(zw, y_bin)
    return (zw if rot is None else rotate(zw, rot)), info


def run(name, z, data):
    from loguru import logger
    logger.remove()
    t0 = time.perf_counter()
    trace = ts.MetricTrace(z, data["y_bin"], data["p"], data["beta"], ts.ALGOS, data["opts"],
                           np.eye(2), (), 1.0)
    out = trace._trace_legacy()
    rows = []
    for algo, good, best in zip(ts.ALGOS, out.good, out.best, strict=True):
        for kind, fp in (("good", good), ("best", best)):
            rows.append({"variant": name, "algorithm": algo, "footprint": kind, "area": fp.area,
                         "area_norm": fp.area / out.space.area if out.space.area else 0.0,
                         "density_norm": fp.density / out.space.density if out.space.density else 0.0,
                         "purity": fp.purity, "space_area": out.space.area})
    polys = {algo: g.polygon for algo, g in zip(ts.ALGOS, out.good, strict=True)}
    return name, pd.DataFrame(rows), polys, time.perf_counter() - t0


def _plot(clouds, results, data, algo, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    good_color, other_color, fp_color = "#2a78d6", "#c9c8c2", "#eb6834"
    good = data["y_bin"][:, ts.ALGOS.index(algo)]
    titles = {"identity": "Original", "stretch_s2": "Esticada: x vezes 2, y dividido por 2",
              "shear_k1": "Cisalhada: x + y no lugar de x"}

    def area_of(name):
        f = results[name][0]
        return f.loc[(f.algorithm == algo) & (f.footprint == "good"), "area_norm"].item()

    fig, axes = plt.subplots(3, 2, figsize=(12.5, 13.5), facecolor=surface,
                             gridspec_kw={"width_ratios": [1.45, 1], "hspace": 0.38, "wspace": 0.12})
    for row, name in enumerate(CURRENT):
        for col, key in enumerate((f"current_{name}", f"whitened_{name}")):
            ax = axes[row, col]
            z = clouds[key]
            ax.set_facecolor(surface)
            ax.scatter(z[~good, 0], z[~good, 1], s=2.5, color=other_color, linewidths=0, zorder=1)
            ax.scatter(z[good, 0], z[good, 1], s=2.5, color=good_color, linewidths=0, zorder=2)
            geom = results[key][1][algo]
            if geom is not None and not geom.is_empty:
                for part in (geom.geoms if isinstance(geom, MultiPolygon) else [geom]):
                    xs, ys = part.exterior.xy
                    ax.fill(xs, ys, facecolor=fp_color, alpha=0.18, edgecolor="none", zorder=3)
                    ax.plot(xs, ys, color=fp_color, linewidth=1.4, zorder=4)
            ax.set_aspect("equal")
            head = titles[name] if col == 0 else f"{titles[name].split(':')[0]}, depois de normalizar"
            ax.set_title(head, loc="left", fontsize=11.5, color=ink, pad=6)
            note = f"área normalizada = {area_of(key):.3f}".replace(".", ",")
            ax.text(0.02, 0.03, note, transform=ax.transAxes, fontsize=11, color=ink,
                    bbox={"boxstyle": "round,pad=0.3", "facecolor": surface, "edgecolor": muted,
                          "linewidth": 0.6}, zorder=5)
            ax.tick_params(colors=muted, labelsize=8.5)
            for spine in ax.spines.values():
                spine.set_color(muted)
                spine.set_linewidth(0.6)
    fig.text(0.05, 0.965, f"Normalizar a nuvem antes do TRACE torna a footprint de \"{algo}\" igual "
             "nas três transformações", fontsize=14.5, color=ink, weight="bold")
    fig.text(0.05, 0.94,
             "Esquerda: configuração atual (a área muda com a transformação). Direita: depois de "
             "centralizar, deixar a covariância igual à\nidentidade e aplicar a orientação "
             "padronizada (a mesma nuvem e a mesma área nos três casos; transformações de determinante 1).",
             fontsize=10.5, color=muted, va="top")
    fig.text(0.05, 0.898,
             "Ilustração com a matriz de projeção da página do MATILDA aplicada ao nosso PRELIM "
             "(7.693 instâncias). Não é uma reprodução da execução do MATILDA.",
             fontsize=10, color=ink, va="top",
             bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fdf0ea", "edgecolor": fp_color,
                   "linewidth": 0.8})
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=good_color, markersize=6,
                          label=f"instância \"good\" para {algo} (NMAE <= 0,2)"),
               plt.Line2D([], [], marker="o", linestyle="", color=other_color, markersize=6,
                          label="demais instâncias"),
               plt.Line2D([], [], color=fp_color, linewidth=2, label="footprint \"good\" (TRACE)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.05, 0.01), ncol=3,
               frameon=False, fontsize=10.5, labelcolor=ink)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.865, bottom=0.06)
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--figure-algo", default="grad_boost", choices=ts.ALGOS)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    args = parser.parse_args(argv)
    data = ts.load_inputs()
    clouds, orient = {}, {}
    for name, t in MAPS.items():
        clouds[f"whitened_{name}"], orient[name] = normalized(data["z0"] @ t.T, data["y_bin"])
        if name in CURRENT:
            clouds[f"current_{name}"] = data["z0"] @ t.T
    base = clouds["whitened_identity"]
    for name in MAPS:
        z = clouds[f"whitened_{name}"]
        mirror = np.max(np.abs(z - base @ np.array([[0.0, -1.0], [-1.0, 0.0]])))
        print(f"{name:12s} max |z_n - z_n(identity)| {np.max(np.abs(z - base)):.2e}; "
              f"vs its mirror about the 135-degree line {mirror:.2e}; "
              f"orientation angle {orient[name].get('angle_deg', float('nan')):.1f}")
    results = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run, key, z, data) for key, z in clouds.items()]
        for future in futures:
            key, frame, polys, secs = future.result()
            results[key] = (frame, polys)
            print(f"{key:24s} {secs:6.1f}s")
    table = pd.concat([results[k][0] for k in clouds], ignore_index=True)
    args.outdir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.outdir / "trace_whitened.csv", index=False)
    _plot(clouds, results, data, args.figure_algo, args.outdir / "trace_whitened.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
