"""Side-by-side projections: MATILDA's regression page vs an engine run.

Four panels on the same instances, each point coloured by its preprocessed n1
in MATILDA's run (so the same instance has the same colour everywhere):
MATILDA's coordinates, the run's coordinates as written, and the run's
coordinates after the best orthogonal map (rotation/reflection) and after the
best general 2x2 linear map onto MATILDA's (least squares, see
scripts/compare_matilda.py align()). CLOISTER's bounds (solid) and pruned
bounds (dashed) of each tool are drawn with the same maps (visual check).

    .venv-isa/bin/python scripts/plot_regression_comparison.py [--run runs/regression_matilda_compat]
Writes reports/regression/ours_vs_matilda.png.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_matilda import align  # noqa: E402

MATILDA = ROOT / "reference" / "matilda" / "regression" / "matilda_output" / "instancespace-data"
RUN = ROOT / "runs" / "regression_matilda_compat"
OUT = ROOT / "reports" / "regression" / "ours_vs_matilda.png"
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--matilda", type=Path, default=MATILDA)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    mat = pd.read_csv(args.matilda / "coordinates.csv", index_col=0)
    run = pd.read_csv(args.run / "coordinates.csv", index_col=0).reindex(mat.index)
    color = pd.read_csv(args.matilda / "feature_process.csv", index_col=0).loc[mat.index, "n1"]
    zm, zr = mat.to_numpy(float), run.to_numpy(float)

    def bounds(folder):
        return [pd.read_csv(folder / f, index_col=0)[["z_1", "z_2"]].to_numpy(float)
                for f in ("bounds.csv", "bounds_prunned.csv")]

    bm, br = bounds(args.matilda), bounds(args.run)
    al = align(zr, zm)
    ortho = zr @ np.asarray(al["orthogonal"]["matrix"])
    linear = zr @ np.asarray(al["linear"]["matrix"])
    o, li = al["orthogonal"], al["linear"]

    def br_num(v, nd=3):
        return f"{v:.{nd}f}".replace(".", ",")

    ink, muted, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    t_o, t_l = np.asarray(o["matrix"]), np.asarray(li["matrix"])
    info = args.run / "run_info.json"
    mode = (json.loads(info.read_text()).get("perf_boxcox", {}).get("mode", "instancespace")
            if info.is_file() else "instancespace")
    y_norm = "Y bruto" if mode.startswith("raw") else "Y relativo"
    panels = [
        (zm, bm, "MATILDA (página de regressão)", None),
        (zr, br, f"Nosso engine, como gravado ({y_norm})", None),
        (ortho, [b @ t_o for b in br], "Nosso, após o melhor alinhamento ortogonal",
         f"resíduo relativo {br_num(o['relative_residual'], 4)}; rotação {o['angle_deg']:.0f}°"
         + (", com reflexão" if o["reflection"] else "")),
        (linear, [b @ t_l for b in br], "Nosso, após o melhor mapa linear 2x2",
         f"resíduo relativo {br_num(li['relative_residual'], 4)}; valores singulares "
         + " e ".join(br_num(s, 2) for s in li["singular_values"])),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 11), facecolor=surface)
    lim = np.abs(np.vstack([zm, zr, ortho, linear] + [b for _, bs, _, _ in panels for b in bs])).max() * 1.05
    for ax, (z, bnds, title, note) in zip(axes.ravel(), panels):
        ax.set_facecolor(surface)
        sc = ax.scatter(z[:, 0], z[:, 1], c=color.to_numpy(float), cmap=cmap, s=3, linewidths=0)
        for b, style in zip(bnds, ("-", "--")):
            closed = np.vstack([b, b[:1]])
            ax.plot(closed[:, 0], closed[:, 1], style, color="#eb6834", linewidth=1.2)
        ax.set_aspect("equal")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(title, loc="left", fontsize=12, color=ink)
        if note:
            ax.text(0.02, 0.03, note, transform=ax.transAxes, fontsize=10, color=ink,
                    bbox={"boxstyle": "round,pad=0.3", "facecolor": surface, "edgecolor": muted,
                          "linewidth": 0.6})
        ax.tick_params(colors=muted, labelsize=9)
        ax.set_xlabel("z_1", color=muted)
        ax.set_ylabel("z_2", color=muted)
        for spine in ax.spines.values():
            spine.set_color(muted)
            spine.set_linewidth(0.6)
    fig.suptitle(f"Projeções das mesmas {len(zm):,} instâncias: MATILDA e o nosso engine".replace(",", "."),
                 x=0.06, y=0.975, ha="left", fontsize=15, color=ink, weight="bold")
    fig.text(0.06, 0.945, "Cor: n1 pré-processado pelo MATILDA (a mesma instância tem a mesma cor "
             "nos quatro painéis). Escalas iguais nos dois eixos.\nLaranja: fronteira do CLOISTER "
             "(contínua) e fronteira podada (tracejada) de cada ferramenta, com o mesmo mapa dos pontos.",
             fontsize=10.5, color=muted, va="top")
    cbar = fig.colorbar(sc, cax=fig.add_axes([0.89, 0.30, 0.014, 0.40]))
    cbar.set_label("n1 (pré-processado)", color=muted)
    cbar.ax.tick_params(colors=muted, labelsize=9)
    fig.subplots_adjust(left=0.06, right=0.86, top=0.865, bottom=0.05, hspace=0.24, wspace=0.18)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor=surface)
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
