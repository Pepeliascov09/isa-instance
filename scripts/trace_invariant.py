"""The engine's invariant TRACE under every kind of linear map of the space.

Setting of scripts/trace_scale.py (7,693 instances of metadata_matilda.csv,
our PRELIM, the MATILDA page's projection matrix, "good" = NMAE <= 0.2, legacy
TRACE with purity 0.55). For each map T of MAPS the footprints are computed on
z0 @ T.T without the option (stock legacy TRACE) and with it
(isaspace.engine.invariant_frame + invariant_trace_footprints). Writes
reports/regression/trace_invariant.csv and trace_invariant.png.

    .venv-isa/bin/python scripts/trace_invariant.py [--jobs 6] [--figure-algo grad_boost]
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

from isaspace import engine  # noqa: E402

OUTDIR = ROOT / "reports" / "regression"
ROT = engine.rotation_matrix
MAPS = {
    "identity": np.eye(2),
    "stretch_s2": ts.stretch(2),
    "stretch_s4": ts.stretch(4),
    "shear_k1": ts.shear(1),
    "rot30": ROT(np.radians(30)),
    "rot90": ROT(np.pi / 2),
    "rot180": -np.eye(2),
    "reflection": np.diag([1.0, -1.0]),
    "shear_rot30": ts.shear(1) @ ROT(np.radians(30)),
    "reflection_stretch_s2": np.diag([1.0, -1.0]) @ ts.stretch(2),
    "rot90_shear_reflection": ROT(np.pi / 2) @ ts.shear(1) @ np.diag([1.0, -1.0]),
}
FIGURE = ("identity", "stretch_s2", "rot90", "reflection")
TITLES = {"identity": "Original", "stretch_s2": "Esticada: x·2, y/2",
          "rot90": "Girada 90°", "reflection": "Espelhada (y → −y)"}


def _rows(name, option, out, space_area, space_density):
    return [{"variant": name, "option": option, "algorithm": a, "footprint": k, "area": fp.area,
             "area_norm": fp.area / space_area if space_area else 0.0,
             "density_norm": fp.density / space_density if space_density else 0.0,
             "purity": fp.purity, "space_area": space_area}
            for a, g, b in zip(ts.ALGOS, out.good, out.best, strict=True)
            for k, fp in (("good", g), ("best", b))]


def run(name, z, data):
    from loguru import logger
    logger.remove()
    t0 = time.perf_counter()
    stock = ts.MetricTrace(z, data["y_bin"], data["p"], data["beta"], ts.ALGOS, data["opts"],
                           np.eye(2), (), 1.0)._trace_legacy()
    z_inv, rec = engine.invariant_frame(z, data["y_bin"])
    inv = engine.invariant_trace_footprints(z_inv, data["y_bin"], data["p"] + 1, data["beta"],
                                            ts.ALGOS, data["opts"])
    rows = (_rows(name, "stock", stock, stock.space.area, stock.space.density)
            + _rows(name, "invariant", inv, inv.space.area, inv.space.density))
    polys = {"stock": {a: g.polygon for a, g in zip(ts.ALGOS, stock.good)},
             "invariant": {a: g.polygon for a, g in zip(ts.ALGOS, inv.good)}}
    return name, pd.DataFrame(rows), polys, z_inv, rec["reflection"]["applied"], time.perf_counter() - t0


def _panel(ax, z, good, geom, title, note, colors):
    ink, muted, surface, good_color, other_color, fp_color = colors
    ax.set_facecolor(surface)
    ax.scatter(z[~good, 0], z[~good, 1], s=2.5, color=other_color, linewidths=0, zorder=1)
    ax.scatter(z[good, 0], z[good, 1], s=2.5, color=good_color, linewidths=0, zorder=2)
    if geom is not None and not geom.is_empty:
        for part in (geom.geoms if isinstance(geom, MultiPolygon) else [geom]):
            xs, ys = part.exterior.xy
            ax.fill(xs, ys, facecolor=fp_color, alpha=0.18, edgecolor="none", zorder=3)
            ax.plot(xs, ys, color=fp_color, linewidth=1.4, zorder=4)
    ax.set_aspect("equal")
    ax.set_title(title, loc="left", fontsize=11, color=ink, pad=6)
    ax.text(0.02, 0.03, note, transform=ax.transAxes, fontsize=10.5, color=ink,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": surface, "edgecolor": muted, "linewidth": 0.6},
            zorder=5)
    ax.tick_params(colors=muted, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color(muted)
        spine.set_linewidth(0.6)


def _plot(data, results, algo, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#0b0b0b", "#52514e", "#fcfcfb", "#2a78d6", "#c9c8c2", "#eb6834")
    ink, muted, surface, good_color, other_color, fp_color = colors
    good = data["y_bin"][:, ts.ALGOS.index(algo)]
    fig, axes = plt.subplots(2, len(FIGURE), figsize=(4.2 * len(FIGURE), 9.6), facecolor=surface,
                             gridspec_kw={"hspace": 0.3, "wspace": 0.12})
    for col, name in enumerate(FIGURE):
        frame, polys, z_inv = results[name][0], results[name][1], results[name][2]
        z = data["z0"] @ MAPS[name].T

        def area_of(option):
            return frame.loc[(frame.option == option) & (frame.algorithm == algo)
                             & (frame.footprint == "good"), "area_norm"].item()
        _panel(axes[0, col], z, good, polys["stock"][algo], TITLES[name],
               f"área = {area_of('stock'):.3f}".replace(".", ","), colors)
        _panel(axes[1, col], z_inv, good, polys["invariant"][algo],
               f"{TITLES[name].split(':')[0]}, com a opção",
               f"área = {area_of('invariant'):.3f}".replace(".", ","), colors)
    axes[0, 0].set_ylabel("Configuração atual", fontsize=11.5, color=ink, labelpad=8)
    axes[1, 0].set_ylabel("Com --invariant-trace", fontsize=11.5, color=ink, labelpad=8)
    fig.text(0.04, 0.965, f"Com --invariant-trace, a footprint de \"{algo}\" é a mesma sob qualquer mapa "
             "linear da projeção", fontsize=14.5, color=ink, weight="bold")
    fig.text(0.04, 0.935,
             "Em cima: configuração atual (a área normalizada muda com a transformação, inclusive com rotação e "
             "espelho). Embaixo: TRACE no quadro normalizado\n(centrado, covariância identidade, orientação "
             "padronizada e reflexão fixada), com raio isotrópico e anéis canônicos: a mesma nuvem e a mesma "
             "área nos quatro casos.", fontsize=10.5, color=muted, va="top")
    fig.text(0.04, 0.885,
             "Ilustração com a matriz de projeção da página do MATILDA aplicada ao nosso PRELIM "
             "(7.693 instâncias). Não é uma reprodução da execução do MATILDA.",
             fontsize=10, color=ink, va="top",
             bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fdf0ea", "edgecolor": fp_color, "linewidth": 0.8})
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=good_color, markersize=6,
                          label=f"instância \"good\" para {algo} (NMAE <= 0,2)"),
               plt.Line2D([], [], marker="o", linestyle="", color=other_color, markersize=6,
                          label="demais instâncias"),
               plt.Line2D([], [], color=fp_color, linewidth=2, label="footprint \"good\" (TRACE)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.04, 0.01), ncol=3,
               frameon=False, fontsize=10.5, labelcolor=ink)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.84, bottom=0.08)
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--figure-algo", default="grad_boost", choices=ts.ALGOS)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--figure-only", action="store_true",
                        help="only the maps of the figure; the CSV is not rewritten")
    args = parser.parse_args(argv)
    data = ts.load_inputs()
    maps = {k: MAPS[k] for k in FIGURE} if args.figure_only else MAPS
    results = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run, name, data["z0"] @ t.T, data) for name, t in maps.items()]
        for future in futures:
            name, frame, polys, z_inv, reflected, secs = future.result()
            results[name] = (frame, polys, z_inv)
            print(f"{name:24s} {secs:6.1f}s  reflection applied: {reflected}")
    table = pd.concat([results[n][0] for n in maps], ignore_index=True)
    args.outdir.mkdir(parents=True, exist_ok=True)
    if not args.figure_only:
        table.to_csv(args.outdir / "trace_invariant.csv", index=False)
    key = ["algorithm", "footprint"]
    for option in ("stock", "invariant"):
        base = table[(table.variant == "identity") & (table.option == option)].set_index(key)
        print(f"\n{option}: max |d area_norm| / |d purity| vs identity")
        for name in maps:
            g = table[(table.variant == name) & (table.option == option)].set_index(key).loc[base.index]
            print(f"  {name:24s} {np.abs(g.area_norm - base.area_norm).max():.2e}  "
                  f"{np.abs(g.purity - base.purity).max():.2e}  space {g.space_area.iloc[0]:.4f}")
    _plot(data, results, args.figure_algo, args.outdir / "trace_invariant.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
