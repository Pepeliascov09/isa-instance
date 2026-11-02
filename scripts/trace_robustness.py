"""Robustness of the legacy TRACE, with and without the engine's invariant TRACE.

Setting of scripts/trace_scale.py (7,693 instances of metadata_matilda.csv,
our PRELIM, the MATILDA page's projection matrix, "good" = NMAE <= 0.2,
purity 0.55). Two experiments, chosen with --mode:

- noise: Gaussian noise of standard deviation LEVEL x amplitude added to the
  coordinates (amplitude = the larger of the two axis ranges of the clean
  cloud), 20 seeds per level, TRACE without and with the option; writes
  trace_robustness_noise.csv (one row per algorithm, footprint, level, seed,
  option, plus the clean cloud as level 0) and trace_robustness_reflection.csv
  (the reflection statistic of every noisy cloud).
- pilot: PILOT (numerical, 10 tries) with general.seed 0..4 on the same
  PRELIM x and y, then TRACE without and with the option on each z; writes
  trace_robustness_pilot.csv and the PILOT errors.

The engine's default is unchanged; the option is called as the engine calls
it (isaspace.engine.invariant_frame + invariant_trace_footprints).

    .venv-isa/bin/python scripts/trace_robustness.py --mode noise [--jobs 7]
    .venv-isa/bin/python scripts/trace_robustness.py --mode noise --invariant-only \
        --levels 1e-8 1e-6 --tag _merged          # the option alone, after the near-duplicate merge
    .venv-isa/bin/python scripts/trace_robustness.py --mode pilot [--jobs 3]
    .venv-isa/bin/python scripts/trace_robustness.py --mode figure     # trace_robustness.png from the CSVs
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import trace_scale as ts  # noqa: E402

from isaspace import engine  # noqa: E402

OUTDIR = ROOT / "reports" / "regression"
LEVELS = (1e-8, 1e-6, 1e-4, 1e-2)
SEEDS = 20
PILOT_SEEDS = 5


def _rows(tags, out):
    space_area, space_density = out.space.area, out.space.density
    return [{**tags, "algorithm": a, "footprint": k, "area": fp.area,
             "area_norm": fp.area / space_area if space_area else 0.0,
             "density_norm": fp.density / space_density if space_density else 0.0,
             "purity": fp.purity, "space_area": space_area}
            for a, g, b in zip(ts.ALGOS, out.good, out.best, strict=True)
            for k, fp in (("good", g), ("best", b))]


def both(tags, z, data, invariant_only=False):
    """TRACE without (stock) and with the option on z; rows plus the reflection record."""
    from loguru import logger
    logger.remove()
    t0 = time.perf_counter()
    rows = []
    if not invariant_only:
        stock = ts.MetricTrace(z, data["y_bin"], data["p"], data["beta"], ts.ALGOS, data["opts"],
                               np.eye(2), (), 1.0)._trace_legacy()
        rows += _rows({**tags, "option": "stock"}, stock)
    z_inv, rec = engine.invariant_frame(z, data["y_bin"])
    inv = engine.invariant_trace_footprints(z_inv, data["y_bin"], data["p"] + 1, data["beta"],
                                            ts.ALGOS, data["opts"])
    rows += _rows({**tags, "option": "invariant"}, inv)
    refl = {**tags, "skew_before": rec["reflection"]["value_before"],
            "reflection_applied": rec["reflection"]["applied"], "tie": rec["reflection"]["tie"],
            "points_merged": rec.get("near_duplicates", {}).get("points_merged")}
    return rows, refl, time.perf_counter() - t0


def noise_job(level, seed, data, amplitude, invariant_only=False):
    rng = np.random.default_rng(seed)
    z = data["z0"] + rng.normal(0.0, level * amplitude, size=data["z0"].shape)
    return both({"level": level, "seed": seed}, z, data, invariant_only)


def pilot_job(seed, x, y, feat_labels, data):
    from loguru import logger
    from instancespace.data.options import InstanceSpaceOptions
    from instancespace.stages.pilot import PilotStage
    logger.remove()
    opts = InstanceSpaceOptions.from_dict({"general": {"seed": seed},
                                           "pilot": {"analytic": False, "ntries": 10}})
    t0 = time.perf_counter()
    out = PilotStage.pilot(x, y, feat_labels, opts.pilot, opts.general, parallel_options=opts.parallel)
    z = np.asarray(out.z, dtype=float)
    rows, refl, secs = both({"pilot_seed": seed}, z, data)
    info = {"pilot_seed": seed, "error": float(np.ravel(out.error)[0]) if np.size(out.error) else None,
            "A": np.asarray(out.a).tolist(), "pilot_s": round(time.perf_counter() - t0 - secs, 1),
            **refl}
    return rows, info, secs


def prelim_xy():
    """PRELIM's x and y of the regression setting (the inputs PILOT saw)."""
    from loguru import logger
    from instancespace import InstanceSpace
    from instancespace.data import metadata as is_metadata
    from instancespace.data.options import InstanceSpaceOptions
    from instancespace.stages.prelim import PrelimStage
    from instancespace.stages.preprocessing import PreprocessingStage
    logger.remove()
    meta = is_metadata.from_csv_file(ts.METADATA)
    opts = InstanceSpaceOptions.from_dict({
        "selvars": {"feats": [f"feature_{f}" for f in ts.FEATS],
                    "algos": [f"algo_{a}" for a in ts.ALGOS]}})
    isp = InstanceSpace(meta, opts)
    pre = isp.run_stage(PreprocessingStage)
    out = isp.run_stage(PrelimStage)
    return np.asarray(out.x, float), np.asarray(out.y, float), [str(f) for f in pre.feat_labels]


def run_noise(args, data):
    amplitude = float(np.max(data["z0"].max(axis=0) - data["z0"].min(axis=0)))
    print(f"amplitude of the clean cloud: {amplitude:.4f}")
    rows, refl = [], []
    base_rows, base_refl, _ = both({"level": 0.0, "seed": -1}, data["z0"], data, args.invariant_only)
    rows += base_rows
    refl.append(base_refl)
    jobs = [(level, seed) for level in args.levels for seed in range(SEEDS)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(noise_job, level, seed, data, amplitude, args.invariant_only): (level, seed)
                   for level, seed in jobs}
        for n, future in enumerate(futures, 1):
            r, f, secs = future.result()
            rows += r
            refl.append(f)
            level, seed = futures[future]
            print(f"[{n}/{len(jobs)}] level {level:g} seed {seed:2d} {secs:6.1f}s", flush=True)
    pd.DataFrame(rows).to_csv(args.outdir / f"trace_robustness_noise{args.tag}.csv", index=False)
    pd.DataFrame(refl).assign(amplitude=amplitude).to_csv(
        args.outdir / f"trace_robustness_reflection{args.tag}.csv", index=False)


def run_pilot(args, data):
    x, y, feats = prelim_xy()
    rows, infos = [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(pilot_job, seed, x, y, feats, data) for seed in range(PILOT_SEEDS)]
        for future in futures:
            r, info, secs = future.result()
            rows += r
            infos.append(info)
            print(f"pilot seed {info['pilot_seed']} error {info['error']:.2f} ({info['pilot_s']}s PILOT, "
                  f"{secs:.0f}s TRACE) reflection {info['reflection_applied']}", flush=True)
    pd.DataFrame(rows).to_csv(args.outdir / "trace_robustness_pilot.csv", index=False)
    (args.outdir / "trace_robustness_pilot.json").write_text(json.dumps(infos, indent=1))


def _deltas(noise, option, level):
    """Per-seed differences to the clean cloud for one option and level.

    Seeds whose space footprint is empty (area 0: every normalized area is 0
    by construction) are listed separately and left out of the differences.
    A "best" footprint is present when its absolute area is > 0.
    """
    key = ["algorithm", "footprint"]
    base = noise[(noise.level == 0) & (noise.option == option)].set_index(key)
    sub = noise[(noise.level == level) & (noise.option == option)]
    collapsed = sorted(int(s) for s in sub[sub.space_area == 0].seed.unique())
    ok = sub[sub.space_area > 0].set_index(key + ["seed"])
    cols = ["area_norm", "density_norm", "purity"]
    d = (ok[cols] - base[cols].reindex(ok.index.droplevel("seed")).to_numpy()).abs()
    present = ok.xs("best", level="footprint").area > 0
    base_present = base.xs("best", level="footprint").area > 0
    flips = {a: int(present.xs(a, level="algorithm").ne(base_present[a]).sum()) for a in ts.ALGOS}
    return d, collapsed, flips


def summarize(noise, pilot):
    out = {}
    for option in ("stock", "invariant"):
        rows = []
        for level in LEVELS:
            d, collapsed, flips = _deltas(noise, option, level)
            good, best = d.xs("good", level="footprint"), d.xs("best", level="footprint")
            rows.append({"level": level, "space_collapsed_seeds": len(collapsed),
                         "median_d_area_good": good.area_norm.median(), "max_d_area_good": good.area_norm.max(),
                         "max_d_area_best": best.area_norm.max(), "max_d_density_good": good.density_norm.max(),
                         "max_d_purity_good": good.purity.max(), "max_d_purity_best": best.purity.max(),
                         "best_appear_or_vanish": sum(flips.values()),
                         "flips_by_algorithm": {a: n for a, n in flips.items() if n}})
        out[option] = pd.DataFrame(rows)
    pil = {}
    if pilot is not None:
        key = ["algorithm", "footprint"]
        for option in ("stock", "invariant"):
            sub = pilot[pilot.option == option]
            piv = sub.pivot_table(index=key, columns="pilot_seed", values="area_norm")
            rng = piv.max(axis=1) - piv.min(axis=1)
            pil[option] = {"range_area_norm_good_max": float(rng.xs("good", level=1).max()),
                           "range_area_norm_good_mean": float(rng.xs("good", level=1).mean()),
                           "range_area_norm_best_max": float(rng.xs("best", level=1).max()),
                           "space_area": sub.groupby("pilot_seed").space_area.first().round(4).to_dict(),
                           "best_present_counts": sub[sub.footprint == "best"].groupby("algorithm").area
                           .apply(lambda s: int((s > 0).sum())).to_dict()}
    return out, pil


def figure(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    noise = pd.read_csv(args.outdir / "trace_robustness_noise.csv")
    pilot_path = args.outdir / "trace_robustness_pilot.csv"
    pilot = pd.read_csv(pilot_path) if pilot_path.is_file() else None
    ink, muted, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    col = {"stock": "#eb6834", "invariant": "#2a78d6"}
    label = {"stock": "configuração atual", "invariant": "com --invariant-trace"}
    floor = 1e-6
    fig, axes = plt.subplots(1, 3 if pilot is not None else 2, figsize=(15.5, 5.6), facecolor=surface)
    # (1) per-seed max |d area_norm| over the 16 footprints, by level; collapsed seeds as crosses on top
    ax = axes[0]
    for option in ("stock", "invariant"):
        off = -0.13 if option == "stock" else 0.13
        xs, ys, cx = [], [], []
        for i, level in enumerate(LEVELS):
            d, collapsed, _ = _deltas(noise, option, level)
            per_seed = d.area_norm.groupby(level="seed").max()
            for seed, v in per_seed.items():
                xs.append(i + off + np.random.default_rng(int(seed)).uniform(-0.05, 0.05))
                ys.append(max(v, floor))
            cx += [i + off + np.random.default_rng(s).uniform(-0.05, 0.05) for s in collapsed]
        ax.scatter(xs, ys, s=18, color=col[option], alpha=0.75, linewidths=0, label=label[option])
        if cx:
            ax.scatter(cx, np.full(len(cx), 1.6), s=46, marker="x", color=col[option], linewidths=1.4,
                       label=f"espaço vazio ({len(cx)} sementes)")
    ax.set_yscale("log")
    ax.set_ylim(floor / 2, 3)
    ax.set_xticks(range(len(LEVELS)))
    ax.set_xticklabels([f"{lv:g}" for lv in LEVELS])
    ax.set_xlabel("desvio do ruído / amplitude da nuvem\n(linha pontilhada: Δ = 0, desenhado em 10⁻⁶)", color=muted)
    ax.set_ylabel("maior |Δ área normalizada| entre as 16 footprints, por semente", color=muted, fontsize=9)
    ax.axhline(floor, color=muted, linewidth=0.6, linestyle=":")
    ax.set_title("Ruído nas coordenadas: variação da área", loc="left", fontsize=11.5, color=ink)
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    # (2) best footprints appearing or vanishing (presence = absolute area > 0)
    ax = axes[1]
    width = 0.38
    for j, option in enumerate(("stock", "invariant")):
        counts = [sum(_deltas(noise, option, level)[2].values()) for level in LEVELS]
        ax.bar(np.arange(len(LEVELS)) + (j - 0.5) * width, counts, width, color=col[option], label=label[option])
        for i, c in enumerate(counts):
            ax.text(i + (j - 0.5) * width, c + 0.6, str(c), ha="center", fontsize=9, color=ink)
    ax.set_xticks(range(len(LEVELS)))
    ax.set_xticklabels([f"{lv:g}" for lv in LEVELS])
    ax.set_xlabel("desvio do ruído / amplitude da nuvem", color=muted)
    ax.set_ylabel(f"footprints \"best\" que aparecem ou somem\n({SEEDS} sementes × {len(ts.ALGOS)} algoritmos)",
                  color=muted, fontsize=9)
    ax.set_title("Ruído: footprints \"best\" instáveis", loc="left", fontsize=11.5, color=ink)
    ax.legend(frameon=False, fontsize=9.5)
    # (3) PILOT seeds
    if pilot is not None:
        ax = axes[2]
        for j, option in enumerate(("stock", "invariant")):
            sub = pilot[(pilot.option == option) & (pilot.footprint == "good")]
            piv = sub.pivot_table(index="algorithm", columns="pilot_seed", values="area_norm").loc[ts.ALGOS]
            for i, a in enumerate(ts.ALGOS):
                ax.scatter(np.full(piv.shape[1], i + (j - 0.5) * 0.3), piv.loc[a], s=22, color=col[option], alpha=0.8,
                           linewidths=0, label=label[option] if i == 0 else None)
        ax.set_xticks(range(len(ts.ALGOS)))
        ax.set_xticklabels(ts.ALGOS, rotation=35, ha="right", fontsize=8.5)
        ax.set_ylabel("área normalizada \"good\" (uma marca por semente do PILOT)", color=muted, fontsize=9)
        ax.set_title(f"{PILOT_SEEDS} sementes do PILOT (mesmo erro, mapas distintos)", loc="left",
                     fontsize=11.5, color=ink)
        ax.legend(frameon=False, fontsize=9.5)
    for ax in axes:
        ax.set_facecolor(surface)
        ax.tick_params(colors=muted, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(muted)
            spine.set_linewidth(0.6)
    fig.suptitle("Robustez do TRACE (7.693 instâncias, matriz da página do MATILDA; ilustração, não reprodução do MATILDA)",
                 x=0.02, ha="left", fontsize=12.5, color=ink, weight="bold")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.2, wspace=0.3)
    fig.savefig(args.outdir / "trace_robustness.png", dpi=150, facecolor=surface)
    out, pil = summarize(noise, pilot)
    pd.set_option("display.width", 250)
    for option, frame in out.items():
        print(f"\n{option}:\n{frame.to_string(index=False)}")
    print("\npilot seeds:", json.dumps(pil, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mode", choices=("noise", "pilot", "figure"), required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--levels", type=float, nargs="+", default=list(LEVELS),
                        help="noise levels of --mode noise (default: all four)")
    parser.add_argument("--invariant-only", action="store_true",
                        help="--mode noise: skip the stock TRACE (only the option)")
    parser.add_argument("--tag", default="",
                        help="suffix of the CSVs written by --mode noise (e.g. _merged)")
    args = parser.parse_args(argv)
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.mode == "figure":
        figure(args)
        return 0
    data = ts.load_inputs()
    (run_noise if args.mode == "noise" else run_pilot)(args, data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
