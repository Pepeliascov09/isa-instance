# Engine output folder format

Contract between the writer, `isaspace.engine.run_instancespace` (Python 3.12,
`.venv-isa`, instancespace 0.3.0), and the reader,
`isaspace.ui.loader_is.load_is_output`. One folder corresponds to one run on a
`metadata.csv`. The versioned folders are in `resultados/is/<name>/` and are
written by `scripts/run_is_all.py`.

Runs launched from the interface (the "New instance space" block) go to
`runs/<name>_<YYYYMMDD-HHMMSS>/`, outside git. The engine runs in a subprocess
(`python -m isaspace.engine --metadata ... --outdir ... --options '<json>' [--no-orient] [--upstream-compat]`,
launched by `isaspace.ui.runner`), and the folder follows this contract with
two extra items that the engine does not touch:

- `input/`: the uploaded files (`metadata.csv` and, if uploaded,
  `annotations.json` and `feature_info.csv`); the engine reads from here;
- `run.log`: the whole subprocess output (instancespace logs and, on error,
  the traceback). The lines that start with `@@isa` are the progress protocol:
  `@@isa stage <NAME>` before each stage, `@@isa ok <folder>` at the end and
  `@@isa error <message>` on failure (exit code 1). Only the one-line error
  message reaches the interface; the traceback stays in the log.

The legacy `resultados/isa/<name>/` (pyispace, read by `isaspace/ui/loader.py`)
has another format and does not follow this contract.

## General conventions

- **Complete folder.** `run_info.json` is written last. A folder without it is
  an incomplete run, and the loader refuses it. On a rerun, the engine deletes
  only the files listed here, before writing; it refuses a folder that has
  files with these names but no `run_info.json` of its own
  (`generated_by` must be `"isaspace.engine.run_instancespace"`).
- **CSV.** Comma separator, header on the first line, UTF-8, decimal point, no
  comment lines. Floats in pandas' full representation, except where rounding
  is stated.
- **`Row` in the per-instance files.** It is the **instance label** (the
  metadata's `instances` column), not a counter. It must be read as text
  (`dtype={"Row": str}`): the label `"1"` is not the integer 1. All
  per-instance files have the same rows, in the same order (the metadata's).
  With the default options, every metadata instance appears; if
  `selvars.small_scale_flag`, `selvars.file_idx_flag` or `selvars.density_flag`
  are turned on, it is a subset (`run_info.n_instances` < `n_instances_input`;
  see [Instance subsets](#instance-subsets)).
- **Booleans** are written as `True` / `False`.
- **Empty field** means missing (NaN, or `None` for names).
- **Names** of algorithms and features come without the `algo_` / `feature_`
  prefixes.
- **Algorithm order:** that of the `algorithm_raw.csv` columns, equal to
  `run_info.algorithms`. Portfolio indices refer to this order.
- **Files whose absence is meaningful:** `coordinates_trace.csv` (no jitter
  and no invariant TRACE) and the `footprint_*.csv` (empty footprint).
- **Origin of each file:** *sc* = written by instancespace's
  `Model.save_to_csv`; *eng* = written by the engine.

## Index

| file | origin | one row per | present |
|---|---|---|---|
| `run_info.json` | eng | — | always |
| `run_options.json` | eng | — | always |
| `metadata.csv` | eng (copy) | input instance | always |
| `annotations.json` | eng (copy) | — | if next to the input metadata |
| `degenerate_report.csv` | eng (copy) | feature dropped before the engine | if next to the input metadata |
| `feature_info.csv` | eng (copy) | received feature | if next to the input metadata |
| `coordinates.csv` | eng | instance | always |
| `coordinates_trace.csv` | eng | instance | only with jitter |
| `projection_matrix.csv` | sc | axis (z_1, z_2) | always |
| `pilot_r2.csv` | eng | feature or algorithm | always |
| `feature_raw.csv`, `feature_process.csv` | sc | instance | always |
| `algorithm_raw.csv`, `algorithm_process.csv` | sc | instance | always |
| `algorithm_bin.csv` | sc | instance | always |
| `good_algos.csv`, `beta_easy.csv`, `portfolio.csv` | sc | instance | always |
| `sifted_report.csv` | eng | input feature | always |
| `sifted_correlations.csv` | eng | feature x algorithm pair | always (may have only the header) |
| `sifted_silhouette.csv` | eng | k tried | always (may have only the header) |
| `algorithm_svm.csv`, `portfolio_svm.csv` | sc | instance | always |
| `pythia_proba.csv`, `pythia_selection.csv` | eng | instance | always |
| `pythia_confusion.csv` | eng | algorithm | always |
| `svm_table.csv` | sc | algorithm, plus `Oracle` and `Selector` | always |
| `bounds.csv`, `bounds_prunned.csv` | sc | boundary vertex | always |
| `footprint_<algo>_<good\|best>.csv` | sc | vertex | only if not empty |
| `footprint_space.csv`, `footprint_hard.csv` | eng | vertex | only if not empty |
| `footprint_performance.csv` | sc | algorithm | always |

---

## Run

### `run_info.json` (eng)

JSON object.

| key | type | content |
|---|---|---|
| `generated_by` | str | `"isaspace.engine.run_instancespace"`; marks the folder as the engine's |
| `generated_at` | str | local ISO 8601 date and time, in seconds |
| `instancespace_version`, `python` | str | versions used |
| `input_metadata` | str | absolute path of the metadata read |
| `n_instances_input`, `n_instances` | int | metadata rows and rows in the per-instance files |
| `instance_subset` | dict | `{"selection", "n_labels_before", "n_instances", "labels_filtered"}`, plus `reason` when the labels were filtered; see [Instance subsets](#instance-subsets) |
| `n_features_input`, `n_features_selected` | int | metadata features and features chosen by SIFTED |
| `algorithms` | list[str] | canonical algorithm order |
| `has_source` | bool | whether the metadata had a `source` column |
| `annotation_types` | dict | `{"file": "annotations.json" or null, "declared": {annotation: type}}` |
| `auxiliary_files` | list[str] | which of `annotations.json`, `degenerate_report.csv` and `feature_info.csv` were copied |
| `good_rule` | str | the rule of `algorithm_bin.csv`, e.g. `"good = algo_* >= 0.5"` |
| `orientation` | dict | the standard rotation of the geometric outputs; see [Orientation](#orientation) |
| `upstream_compat` | dict | `{"enabled", "identical_to", "options_base"}`, plus `not_identical_because` when `preproc` is on; see [Upstream compatibility](#upstream-compatibility) |
| `preproc` | dict | `{"mode": null}` (instancespace's PRELIM), or the paper preprocessing that replaced it; see [Paper preprocessing](#paper-preprocessing) |
| `perf_boxcox` | dict | `{"mode": "instancespace"}`, or the raw-performance Box-Cox that replaced PRELIM's; see [Raw-performance Box-Cox](#raw-performance-box-cox-matlab-2020) |
| `invariant_trace` | dict | `{"enabled": false}`, or the whitening, orientation, reflection and TRACE changes of the invariant TRACE; see [Invariant TRACE](#invariant-trace) |
| `timings_s` | dict | seconds per stage (`PREPROCESSING` … `TRACE`), plus `near_duplicate_check`, `build_total` and `writing` |
| `trace_robustness` | dict | see below |
| `footprint_files` | dict | `{algo: {"good": file or null, "best": file or null}}`; see TRACE |
| `special_footprints` | dict | `{"space": {...}, "hard": {...}}`; see TRACE |
| `pythia` | dict | PYTHIA diagnostic counts; see PYTHIA |
| `files` | list[str] | files of this folder written by the engine |
| `warnings` | list[str] | inconsistencies the engine detected while building the files; empty is expected |
| `instancespace_warnings` | list[str] | WARNING-or-above messages of the instancespace log, without repetition |
| `python_warnings` | list[dict] | `{category, message, n}`: Python warnings captured during the run, with counts |

`good_rule` has one of four forms, following the PRELIM rule
(prelim.py:120-170): `good = algo_* >= ε` (higher is better, absolute),
`good = algo_* <= ε` (lower is better, absolute), `good = 1 - algo_*/best <= ε`
(higher is better, relative) and `good = algo_*/best - 1 <= ε` (lower is
better, relative).

`trace_robustness` records the correction of near-coincident projection points
before TRACE. The legacy TRACE alpha shape returns an empty polygon when there
are **distinct** points ~1e-14 apart.

- Always present:
  - `threshold` (1e-6);
  - `near_duplicate_pairs`: all pairs closer than the threshold;
  - `identical_pairs`: the pairs at distance 0; TRACE already merges them with
    `np.unique`, so they do no harm;
  - `distinct_close_pairs`: pairs between distinct positions;
  - `min_distance_distinct_before`;
  - `rule`;
  - `jitter_applied`.
- When `jitter_applied` is `true`:
  - `jitter_scale` (1e-6), `jitter_seed` (0) and `jitter_distribution`;
  - `perturbed_positions` and `perturbed_points`;
  - `perturbed_labels`: the `Row` labels that were moved;
  - `max_shift`;
  - `min_distance_distinct_after` and `distinct_close_pairs_after`;
  - `applied_to`: TRACE only; `coordinates.csv` keeps the PILOT z and the
    perturbed z goes to `coordinates_trace.csv`; PYTHIA used the PILOT z and
    CLOISTER does not use z.
- `reason_no_jitter` appears when the correction was turned off
  (`fix_near_duplicates=False`; with `--upstream-compat` its value is
  `"upstream_compat"`).

In the four versioned datasets, only hill-valley needs the jitter (22 pairs of
distinct positions closer than 1e-6, the closest 5.3e-14 apart; 27 points
moved).

### `run_options.json` (eng)

It is `dataclasses.asdict(InstanceSpaceOptions)`: every effective option,
grouped (`parallel`, `perf`, `auto`, `bound`, `norm`, `selvars`, `sifted`,
`pilot`, `cloister`, `pythia`, `trace`, `outputs`, `general`, `prelim`), with
the dataclass field names (`max_perf`, `use_sim`, `purity`…).
`InstanceSpaceOptions.from_dict(json.load(...))` rebuilds the same options.

The engine only changes these library defaults: `perf.max_perf=true`,
`perf.abs_perf=true`, `perf.epsilon=0.5` and `trace.use_sim=false`. Runs from
the interface also set `perf` from the user's choice (there is no default
direction there) and `sifted.k` and `trace.use_sim` from the advanced options.
The loader uses `trace.purity` as the threshold of a "suspect" footprint and
`perf.max_perf` for the tie rule. With `--upstream-compat` the engine changes
no default: the options are the library's, overridden only by `--options`.

### `metadata.csv` (eng)

Byte-for-byte copy of the input metadata. Columns, with prefixes and names
compared case-insensitively:

- `instances`: instance label; becomes the `Row` of the other files;
- `source` (optional): origin of the instance;
- `feature_<f>`: features (numeric);
- `algo_<a>`: performance of each algorithm (numeric);
- any other column is an **annotation**: instancespace ignores it, and the
  loader loads it into `IsResult.instances`, keeping the name or using
  `ann_<name>` if it collides with a derived column.

Annotation types in the loader, by priority:

1. `load_is_output(..., annotation_types={column: type})`: origin `"forced"`;
   this is what the interface uses to change, for the session, the type of an
   inferred annotation;
2. the one declared in `annotations.json`: origin `"declared"`;
3. the heuristic, only without a declaration: origin `"inferred"`. Text or
   bool → `"categorical"`; number → `"numeric"`, except integers with at most 2
   distinct values (a binary code), which become `"categorical"`.

The origin of each type is in `IsResult.annotation_origins`. A CSV does not
store types: the text label `"1"` comes back as a number, quoted or not. That
is why the declaration exists.

### `annotations.json` (eng, optional copy)

JSON object `{annotation: type}`, with `type` ∈:

- `"categorical"`;
- `"numeric"`;
- `"integer"`: numeric with integer values, such as counts;
- `"identifier"`: key or id (in IC7, `row_original`, the row index in the
  OpenML dataset). The value is kept as it came. The column appears in the
  Data Explorer table and in the export, but not in the color and "group by"
  selectors. The heuristic never infers this type: it is only declared or
  chosen in the session.

The keys use the column name in `metadata.csv`. Not every annotation has to be
declared.

The engine validates the file **before** running and refuses three cases:

- unknown type;
- a key that is not an annotation column (it is `instances`, `source`,
  `feature_*` or `algo_*`, or does not exist);
- a numeric type with a non-numeric value, or `integer` with a non-integer
  value.

The declared types also go to `run_info.annotation_types`. The same check
(`loader_is.declared_type_errors`) runs in the loader and in the upload
validation of the interface.

### `degenerate_report.csv` (eng, optional copy)

Measures dropped **before** the engine by the metadata generator (in IC7,
`isaspace.isa.to_isa_metadata`, for zero variance after the outlier clipping
and the z-score). Columns: `feature` (str, without the prefix), `raw_variance`
(float), `iqr` (float) and `reason` (str). One row per dropped measure. Having
only the header means "checked, none was dropped". The absence of the file
means there is no information about drops before the engine.

### `feature_info.csv` (eng, optional copy)

`feature` (str, without the prefix) and `family` (str, free). One row per
received feature, including the degenerate ones. The interface shows the
family as a column in the Features tab, and the row order sets the order of
that table. In IC7, `family` is `model_derived` (CL, CLD, DS, DCP, TD_U, TD_P)
or `geometric`.

The Features tab table (`IsResult.features_table()`) joins
`degenerate_report.csv` (status `dropped_degenerate`) and `sifted_report.csv`,
with `r2_pilot` from `pilot_r2.csv` for the kept features. Its columns are
`feature`, `family` (only with `feature_info.csv`), `status`, `reason`,
`replaced_by`, `max_abs_rho`, `rho_algorithm`, `pval` and `r2_pilot`.

---

## Orientation

PILOT's projection has an arbitrary rotation, so the same kind of region lands
anywhere from one dataset to the next. After the **whole** pipeline (nothing
instancespace computes depends on it), the engine rotates every geometric
output with the convention of pyispace's `adjust_rotation`
(`pyispace/pilot.py:97-103`, called by `train.py:143-150` with
`rotation_adjust=True`):

- an instance is **bad** when at least half of the algorithms are bad for it:
  `n_bad_algos >= n_algorithms / 2`, with `n_bad_algos = n_algorithms −
  NumGoodAlgos`. This is pyispace's rule, the mode of the instance's row of
  `Ybin` being 0 (`scipy.stats.mode` breaks a 3-3 tie towards 0, so a tie counts
  as bad);
- the centroid of the bad instances, seen from the origin (the PILOT z is
  centered), is rotated to **135°: the top left** of the z_1 × z_2 plane;
- only a proper rotation (determinant +1): no reflection, no scaling.

Rotated files: `coordinates.csv`, `coordinates_trace.csv`, every
`footprint_*.csv` (algorithms, `space` and `hard`), `bounds.csv`,
`bounds_prunned.csv`, and `projection_matrix.csv` (as `R · A`, from the
`Model`'s full-precision A, rounded to 4 decimals). Everything else is not
geometry and is identical with or without the rotation: footprint areas,
densities and purities (`footprint_performance.csv`, `special_footprints`),
which instances lie in each footprint, every PYTHIA output and `pilot_r2.csv`
(`tests/test_orientation.py` checks this on the four examples).
`metadata.csv` is never rotated, even if an annotation is called `z_1`.

`run_info.json["orientation"]`:

| key | content |
|---|---|
| `enabled` | whether the orientation was requested (`--no-orient` / `orient=False` and `--upstream-compat` turn it off; on by default) |
| `applied` | whether a rotation was applied |
| `convention`, `bad_instance_rule`, `target_angle_deg` (135) | the rule, in words |
| `n_instances_bad` | instances with most algorithms bad |
| `gradient_r2` | R² of the linear regression of `n_bad_algos` on (z_1, z_2): how much the difficulty follows a direction in the plane (it does not depend on the rotation) |
| `weak_gradient`, `weak_gradient_r2_threshold` (0.3), `warning` | `gradient_r2` below the threshold: the hard region is spread and the convention says little; `warning` is the text (null otherwise) |
| `angle_deg`, `matrix`, `determinant` | the rotation applied (counterclockwise, degrees in (−180, 180]; `matrix` is R, with `z_new = R · z`) |
| `centroid_bad_before`, `centroid_bad_after` | centroid of the bad instances; after the rotation it is at 135° |
| `centroid_bad_distance_over_rms` | its distance to the origin over the RMS radius of the points: small values mean a direction that is poorly defined |
| `gradient_direction_after_deg` | direction of the regression gradient after the rotation (informative: it need not be 135°) |
| `rotated_files` | the files rewritten |
| `reason_not_applied` | when `applied` is false: disabled, no bad instance, or every instance bad (the centroid of all points is the origin, so the direction is undefined; pyispace would rotate by numerical noise) |

In the four examples: iris rotated by 146.7° (7 bad instances, R² 0.46),
diabetes −6.2° (192, R² 0.66), blood-transfusion-service-center 31.0° (192,
R² 0.69) and hill-valley −151.6° (604 of 1212, R² 0.28, **weak**: warning).

## Upstream compatibility

`python -m isaspace.engine ... --upstream-compat` (`upstream_compat=True`)
turns off everything the engine adds to or changes in instancespace's output,
so that every file `Model.save_to_csv` writes (the files marked *sc* in the
index, plus `coordinates.csv`) is **byte-identical** to a plain instancespace
run on the same `metadata.csv` and options:

- options: the library defaults overridden only by `--options` (no engine
  defaults: without `--options`, `perf.max_perf` is false and `perf.epsilon`
  0.2, as in instancespace);
- no TRACE jitter (the near-duplicate pairs are still counted in
  `trace_robustness`, with `reason_no_jitter = "upstream_compat"`), so no
  `coordinates_trace.csv`;
- no orientation (`orientation.reason_not_applied = "disabled (upstream_compat)"`);
- `coordinates.csv` is the one `save_to_csv` wrote.

The other files (`run_info.json`, `sifted_report.csv`, PYTHIA files, the
space and hard footprints, the metadata copy…) are still written, from the
same `Model`, so the interface opens the folder. The reference is
`scripts/run_upstream_reference.py`, which runs instancespace through its
documented path (`metadata.from_csv_file`, `options.from_json_file`,
`InstanceSpace(...).build()`, `model.save_to_csv`) without importing
`isaspace`; `tests/test_upstream_compat.py` checks the equality on iris and
diabetes. instancespace's own seed (`general.seed = 0`) makes its runs
deterministic.

Without jitter, the legacy TRACE problem described in `trace_robustness`
comes back: in hill-valley, compatible mode gives empty good footprints.

## Paper preprocessing

`python -m isaspace.engine ... --preproc paper-mlc2018` (`preproc=` of
`run_instancespace`; not offered by the interface) replaces instancespace's
automatic PRELIM normalization (IQR clipping, Box-Cox, z-score) by the exact
transformation of Muñoz, Villanova, Baatar & Smith-Miles (2018), Mach Learn
107:109-147, Sect. 6.1, for the metadata of that paper
(`reference/matilda/ml_classification/metadata.csv`; any other feature set is
refused):

- F4 scaled from its own [min, max] to [-0.99999, 0.99999] and atanh-transformed;
- Hc, MCX, DNER, SD(nu), F3, L2 and N1 square-rooted; H(X)max and N4 untouched;
- the error rate of every algorithm square-rooted;
- every column z-scored with ddof = 1.

It forces `auto.preproc = false`: PRELIM computes `y_bin`, `beta` and the best
algorithm on the raw error rates and leaves x untouched (checked), and the
transformed x and y enter SIFTED through `run_stage(SiftedStage, x=..., y=...)`,
which instancespace keeps for the later stages. So `feature_process.csv` and
`algorithm_process.csv` hold the transformed matrices and `feature_raw.csv`,
`algorithm_raw.csv` and `algorithm_bin.csv` the raw ones.

`run_info.json["preproc"]`: `mode`, `auto_preproc_requested` (the
`auto.preproc` of the options before it was forced off), `reference`,
`features` (`{feature: "sqrt" | "none" | {"transform", "b", "min", "max"}}`),
`algorithms`, `then`, `zscore_ddof` and `applied_to`. With `--upstream-compat`
the `save_to_csv` files are no longer those of plain instancespace:
`upstream_compat.identical_to` is `null` and
`upstream_compat.not_identical_because` says why.

## Raw-performance Box-Cox (MATLAB 2020)

`python -m isaspace.engine ... --raw-perf-boxcox` (`raw_perf_boxcox=True`;
off by default; in the interface, "Box-Cox of the raw performance" in the
advanced options) replaces the performance matrix PILOT, SIFTED, PYTHIA and
CLOISTER use (`algorithm_process.csv`) by the Box-Cox and z-score of the
**raw** performance, as MATILDA's MATLAB code of 2020 does:

- `algo_*` equal to 0 become eps (2.2e-16); there is no shift, so the values
  must be >= 0 (a negative value is an error);
- lambda per algorithm maximizes the Box-Cox log-likelihood (Nelder-Mead from
  0, as instancespace and MATLAB's `fminsearch`);
- z-score with ddof = 1;
- fitted on every metadata instance, before PRELIM's subset (as instancespace's
  own normalization).

instancespace's PRELIM instead normalizes the performance it uses for "good":
relative to the best algorithm (`algo/best − 1`, or `1 − algo/best` with
`max_perf`) when `perf.abs_perf` is false, the raw values shifted by their
minimum when it is true. So with an absolute threshold the option only drops
that shift (nothing changes when the minimum is 0). `algorithm_bin.csv`,
`beta_easy.csv` and `portfolio.csv` are untouched; the new matrix enters at
SIFTED through `run_stage(SiftedStage, x=..., y=...)`, with PRELIM's x. It needs
`auto.preproc` and `norm.flag` and excludes `--preproc`.

On MATILDA's regression page (`reference/matilda/regression/`) the lambdas
are those of its `model.mat` and `algorithm_process.csv` matches MATILDA's to
1e-13 (`tests/test_raw_perf_boxcox.py`).

`run_info.json["perf_boxcox"]`: `mode` (`"instancespace"` or
`"raw (MATLAB 2020)"`), `rule`, `zeros_replaced_by_eps`, `fitted_on_instances`,
`lambda`, `mu`, `sigma` (per algorithm, in `run_info.algorithms` order) and
`applied_to`. With `--upstream-compat`, `upstream_compat.identical_to` is
`null` and `not_identical_because` says why.

## Invariant TRACE

`python -m isaspace.engine ... --invariant-trace` (`invariant_trace=True`; off
by default; "Invariant TRACE" in the interface's advanced options) makes the
footprints independent of the linear map PILOT happens to return. The legacy
TRACE works in absolute units of z, so a map of determinant 1 (which keeps
every area) changes the footprints, and two of its steps are not even
invariant to rotations and reflections: the alpha-shape ring starts at a
vertex that depends on the orientation and Douglas-Peucker `simplify` keeps
the first vertex fixed (the difference then grows through the purity pruning
and the contradiction removal), and the DBSCAN radius comes from the
axis-aligned bounding box (`stages/trace.py:1437-1440`). With the option:

1. the z TRACE uses (PILOT's, jittered when that was the case) is **centred
   and whitened**, `(z - mean) @ w` with `w` the symmetric inverse square root
   of the covariance (ddof 1), so its covariance is the identity;
2. it is rotated by the **standard orientation** (the centroid of the
   instances where most algorithms are bad goes to 135 degrees; see
   [Orientation](#orientation)), which fixes the rotation but not the
   reflection;
3. the **reflection** is fixed by the skewness of the coordinate along the
   45-degree diagonal, `z @ (1, 1)/sqrt(2)`, which the mirror about the
   135-degree line (the line of the bad centroid) negates: when it is positive
   the frame is mirrored, so the value is never positive. A skewness within
   1e-12 of zero is a tie (exact symmetry): no mirror, `reflection.tie = true`
   and a warning in `invariant_trace.warning`. The statistic's standard error
   is estimated by bootstrap (`reflection.bootstrap`: 500 resamples of the
   instances with replacement, seed 0, the whole frame recomputed on each;
   `se`, `ratio` = |skewness| / SE, `flip_fraction` = resamples with the other
   sign, `skipped` = resamples with a singular covariance); when the ratio is
   below 2 the mirror is not statistically determined (another sample of
   instances could flip it) and `invariant_trace.warning` says so;
4. distinct positions closer than 1e-6 (whitened units; single linkage) are
   **merged** into the mean of their points, no instance removed
   (`near_duplicates`: `tolerance`, `groups`, `positions_merged`,
   `points_merged`, `max_shift`). Without this, instances with identical
   features that a perturbation separates by 1-2e-8 make qhull drop one of
   them as coplanar, `AlphaShape2D.from_points` returns `None` and the alpha
   shape of the whole space is empty (every normalized area 0; 3 of 20 noisy
   clouds at 1e-8 of the amplitude in `reports/regression/trace_robustness.md`,
   `tests/test_invariant_trace.py`). Then the result is rounded to 8 decimals
   (`decimals`), so that the floating-point noise of the map (about 1e-15)
   never reaches TRACE's point-in-polygon counts, whose discrete decisions
   (purity of an intersection, pruning of a triangle) it could otherwise flip;
   the merge does not replace the rounding (different purpose: the merge acts
   at 1e-6, the rounding makes two frames that differ by 1e-15 bit-identical);
5. TRACE runs on that z with two changes (`isaspace.engine.InvariantTrace`,
   everything else as `stages/trace.py`): the DBSCAN radius uses Daszykowski's
   formula with the area of the **minimum-area bounding rectangle** instead of
   the axis-aligned box (the same quantity in the frame that minimizes it;
   invariant to isometries; on the regression page's space it is 1.8% smaller,
   on its good footprints 5-14%), and every polygon is put in **canonical
   form** (exteriors counter-clockwise, holes clockwise, rings starting at the
   vertex farthest from the ring centroid, distances rounded to 12 decimals, a
   tie keeping the first in ring order) before `simplify` and `triangulate`.

Because instancespace's stage runner only accepts its own stages, the stock
TRACE still runs on the same z and its output is replaced (`timings_s` has
both `TRACE` and `TRACE_invariant`). The z TRACE used goes to
`coordinates_trace.csv` and the footprints (`footprint_*.csv`,
`footprint_performance.csv`, `footprint_space.csv`, `footprint_hard.csv`) are
in its frame; `coordinates.csv` keeps PILOT's z and the post-hoc orientation
only rotates `coordinates.csv`, the CLOISTER bounds and
`projection_matrix.csv`. The interface draws the footprints over
`coordinates_trace.csv`, as with jitter.

Verified (`tests/test_invariant_trace.py`, `scripts/trace_invariant.py`,
`scripts/trace_robustness.py`): the
summary is the same to 1e-9 under determinant-1 stretches, shears, rotations
of 30, 90 and 180 degrees, a reflection and their compositions; without the
option every one of them changes it. The option changes the footprints of
the current configuration (on the regression page: good areas by 0.05 on
average, up to 0.11), because the whitened frame is another frame.

`run_info.json["invariant_trace"]`: `enabled`; `whitening` (`mean`, `matrix`,
`rule`); `orientation` (`applied`, `angle_deg`, `n_instances_bad`,
`gradient_r2`, `reason_not_applied`); `reflection` (`statistic`, `rule`,
`value_before`, `value_after`, `applied`, `tie`, `bootstrap`);
`near_duplicates` (`tolerance`, `groups`, `positions_merged`, `points_merged`,
`max_shift`, `rule`); `trace` (`dbscan_radius`, `rings`, `replaces`);
`warning` (tie, or skewness within 2 bootstrap standard errors of zero). With `--upstream-compat`,
`upstream_compat.identical_to` is `null` and `not_identical_because` says why.

## Instance subsets

With `selvars.file_idx_flag` (a file of one-based metadata rows),
`selvars.small_scale_flag` or `selvars.density_flag`, instancespace's PRELIM
keeps a subset of the instances. instancespace 0.3.0 returns the subset's
labels as `PrelimOutput.instlabels`, but `Model.data.inst_labels` keeps every
metadata label, and `Model.save_to_csv` fails ("Shape of passed values is
(100, 2), indices imply (150, 2)"). The engine replaces the labels (and the
sources) by PRELIM's before writing anything, so every per-instance file has
the subset's rows in the metadata's order (`tests/test_fileidx.py`).

`run_info.json["instance_subset"]`: `selection` (`"small_scale"`,
`"fileidx"`, `"density"` or `null`, in PRELIM's order of precedence),
`n_labels_before` (labels in `Model.data` before the fix), `n_instances`,
`labels_filtered` and, when true, `reason`.

---

## Projection (PILOT)

### `coordinates.csv` (eng)

`Row`, `z_1`, `z_2` (float). The **PILOT z, without the TRACE correction**, in
the standard [orientation](#orientation). It is what the interface draws. The engine rewrites this file after `save_to_csv`, which
would write the TRACE z (except with [`--upstream-compat`](#upstream-compatibility), where it is
`save_to_csv`'s own file).

### `coordinates_trace.csv` (eng, optional)

Same columns. The z TRACE used, **only when `trace_robustness.jitter_applied`**.
It differs from `coordinates.csv` only in the rows of `perturbed_labels`, and
by at most `max_shift`. The footprints were computed on this z. The loader
requires consistency: the file exists if, and only if, the jitter was applied.
It exposes the content in `IsResult.coordinates_trace` (or `None`), and uses it
to decide which instances lie inside a footprint
(`IsResult.instances_in_footprint`).

### `projection_matrix.csv` (sc)

`Row` ∈ {`Z_{1}`, `Z_{2}`} (the loader renames them to `z_1`, `z_2`), plus one
column per selected feature. It is the PILOT matrix A in the standard
[orientation](#orientation) (`R · A`), **rounded to 4 decimals**. `z ≈ A · x` holds, with `x` the row of `feature_process.csv`. Full
precision is only in the `Model`.

### `pilot_r2.csv` (eng)

| column | type | content |
|---|---|---|
| `variable` | str | feature or algorithm name |
| `kind` | str | `feature` or `algorithm` |
| `r2` | float | squared correlation between the processed variable and its reconstruction from z (`x̂ = z Bᵀ`, pilot.py:478) |

The rows come first with the selected features, in `feature_raw.csv` order, and
then with the algorithms, in canonical order. `r2` says how much of each
variable the 2D plane explains.

---

## Data and PRELIM

All per instance (`Row`), with one column per feature or algorithm.

- **`feature_raw.csv`**: input values of the features **selected by SIFTED**.
  The others remain in `metadata.csv` (the loader takes them from there).
- **`feature_process.csv`**: the same features after PRELIM: outlier clipping
  at median ± `prelim.iqr_multiplier`·IQR (`bound.flag`), shift to positive
  values, Box-Cox and z-score (`norm.flag`). Both require `auto.preproc`. With
  the defaults, each column has mean 0 and standard deviation 1.
- **`algorithm_raw.csv`**: the input `algo_*`.
- **`algorithm_process.csv`**: the performance PILOT and SIFTED use.
  - With `abs_perf` it is the raw value; with relative performance it is
    `1 − algo/best` (or `algo/best − 1` without `max_perf`).
  - It is then shifted to positive values and goes through Box-Cox and z-score
    (`auto.preproc` and `norm.flag`; prelim.py:922).
  - With `--raw-perf-boxcox` it is instead the Box-Cox and z-score of the raw
    values (see [Raw-performance Box-Cox](#raw-performance-box-cox-matlab-2020)).
- **`algorithm_bin.csv`**: bool, "good" according to `run_info.good_rule` (the
  instancespace `y_bin`).
- **`good_algos.csv`**: `NumGoodAlgos` (int), the number of good algorithms in
  the instance. The loader adds `instances["n_bad_algos"]` = number of
  algorithms − `NumGoodAlgos` (the difficulty variable of the
  [orientation](#orientation)).
- **`beta_easy.csv`**: `IsBetaEasy` (bool), equal to
  `NumGoodAlgos > perf.beta_threshold × n_algorithms`.
- **`portfolio.csv`**: `Best_Algorithm` (int), **1-based** index of the best
  algorithm by `algo_*` (argmax with `max_perf`, argmin without). **Ties are
  broken at random** with `general.seed`. Always between 1 and n. The loader
  converts it to a name in `instances["best_algo"]`.

### Ties for the best observed value (loader)

The loader does not trust `portfolio.csv` where several algorithms share the
best value. It counts the ties with the PRELIM rule
(`compute_binary_performance`: NaN is the worst value, and an algorithm is
tied at the top when `np.equal(y_raw, y_best)`, with `y_best` the instance's
max, or min without `max_perf`), in two columns of `IsResult.instances`:

- `n_tied_best` (int): algorithms sharing the best value; 0 when the instance
  has no values;
- `best_algo_or_tie` (str): the best algorithm when `n_tied_best == 1`,
  `"tie"` when it is larger, `None` when it is 0.

Where there is no tie, the loader checks that `portfolio.csv` names the unique
best algorithm and raises an error otherwise. In the four versioned datasets
ties are common: iris 123 of 150 instances, diabetes 217 of 768,
blood-transfusion-service-center 215 of 748, hill-valley 54 of 1212.

---

## SIFTED

### `sifted_report.csv` (eng)

One row per metadata feature, in metadata order.

| column | type | content |
|---|---|---|
| `feature` | str | name |
| `status` | str | `kept`, `dropped_correlation`, `dropped_redundancy`; rarely `dropped_preprocessing` (removed before SIFTED) or `undetermined` (inconsistent reconstruction, also recorded in `run_info.warnings`) |
| `rho` | float | the correlation with the largest absolute value between the feature and the algorithms, with its sign |
| `rho_algo` | str | algorithm of that correlation |
| `pval` | float | p-value of that same correlation |
| `n_algos_sig` | int | algorithms with \|rho\| ≥ `sifted.rho` and p ≤ `sifted.pval` |
| `cluster` | int or empty | cluster (1..k) of the features that passed the correlation filter, when there was clustering |
| `kept_instead` | str or empty | only in `dropped_redundancy`: the feature kept in the same cluster |

Rules, reconstructed from `Model.sifted` (sifted.py:774-808 and 1056-1078):

- A feature **passes the correlation filter** when it:
  - is the one most correlated with some algorithm, **or**
  - has \|rho\| ≥ `sifted.rho` with p ≤ `sifted.pval` for some algorithm.
- Those that do not pass are `dropped_correlation`.
- **Clustering:** if more than 3 features and more than `sifted.k` remain,
  they are grouped into `sifted.k` clusters, and a genetic algorithm keeps
  **exactly one per cluster**. The others are `dropped_redundancy`.
- Without clustering, every feature that passed the correlation filter is
  `kept`.

### `sifted_correlations.csv` (eng)

Long format, with the full matrix: one row per feature x algorithm pair, in the
columns `feature`, `algorithm`, `rho` and `pval` (float). It is the Pearson
correlation between the processed feature and the processed performance
(`algorithm_process.csv`), over every feature that entered SIFTED. It has only
the header if SIFTED computed no correlations. The loader exposes the long
format and the matrices `IsResult.sifted_rho` and `IsResult.sifted_pval`
(feature x algorithm).

### `sifted_silhouette.csv` (eng)

| column | type | content |
|---|---|---|
| `k` | int | number of clusters tried: 3 .. (features that passed the correlation filter) − 1 |
| `silhouette` | float | mean silhouette with correlation distance |
| `used` | bool | `k == sifted.k`; the k actually used, fixed in the options |
| `best` | bool | the k with the highest silhouette; instancespace only suggests it in the log, it does not use it |

It has only the header when there was no clustering. In the versioned
datasets the k used is 6 in all four; the highest silhouette is at k = 3 in
diabetes and k = 4 in hill-valley.

---

## PYTHIA

PYTHIA trains one classifier per algorithm (SVM by default,
`pythia.classifier`) that predicts "good" (`algorithm_bin.csv`) from z. The
hyperparameters are tuned by stratified cross-validation with
`pythia.cv_folds` folds.

- **`algorithm_svm.csv`** (sc): bool, `y_hat`. It is the `predict()` of the
  final classifier, **in sample**. The loader puts it in `algo_<a>_svm`.
- **`portfolio_svm.csv`** (sc): `Best_Algorithm` (int), equal to
  `selection0`, **0-based** index, with **-1 = none**. The loader converts it
  to a name in `instances["best_algo_svm"]`.

### `pythia_proba.csv` (eng)

`Row`, then one `<algo>` column per algorithm, then one `<algo>_hat` per
algorithm, in canonical order. Every value is a float in [0, 1] and means
**P(bad)**: the probability (`predict_proba`, with Platt scaling for the SVM)
that the algorithm is **not** good on the instance. P(good) = 1 − value.

- **`<algo>` = `pr0_sub`, the default:** **out-of-sample** probability, from
  `cross_val_predict` with the tuned classifier. Each instance is evaluated by
  a model that did not see it. It is the honest estimate.
- **`<algo>_hat` = `pr0_hat`:** the final model, trained on all instances and
  evaluated on them, **in sample**. It is more optimistic.
- `y_hat` (`algorithm_svm.csv`) can disagree with `pr0_hat < 0.5`, because the
  SVC's `predict` and `predict_proba` are not equivalent.
  `run_info.pythia.y_hat_disagrees_with_pr0_hat` counts the pairs in
  disagreement.

The engine refuses, before running, algorithms whose name clashes with
`<other>_hat`. The loader exposes `IsResult.pythia_proba` (pr0_sub) and
`IsResult.pythia_proba_hat` (pr0_hat), both with columns = algorithms.

### `pythia_confusion.csv` (eng)

`Algorithm` (str), `tn`, `fp`, `fn`, `tp` (int). The confusion matrix per
algorithm: the truth is "good" (`algorithm_bin.csv`), and the prediction is
the cross-validation one (`y_sub`, out of sample).

- positive = good;
- `tn + fp` = bad instances;
- `fn + tp` = good instances;
- each row sums to `n_instances`.

Accuracy, precision and recall computed from here match the `CV_model_*`
columns of `svm_table.csv`. The engine checks this, because instancespace uses
another column order in its evaluation path.

### `pythia_selection.csv` (eng)

`Row`, `selection0`, `selection1` (algorithm name; empty = none).

- **`selection0`:** among the algorithms with `y_hat` true, the one with the
  highest cross-validation precision. Empty when none is predicted good. It
  is the same as `portfolio_svm.csv`.
- **`selection1`:** equal to `selection0`, but, when there is no
  recommendation, it uses the algorithm with the largest fraction of good
  instances. Never empty.
- `run_info.pythia` has the counts `instance_algorithm_pairs`,
  `y_hat_disagrees_with_pr0_hat`, `selection0_none` and
  `selection1_differs_from_selection0`.

### `svm_table.csv` (sc)

`Row` is an algorithm, `Oracle` or `Selector`. Values rounded to 3 decimals;
percentages to 1 decimal; empty cell where it does not apply.

| column | algorithm | `Oracle` | `Selector` |
|---|---|---|---|
| `Avg_Perf_all_instances`, `Std_Perf_all_instances` | mean and std of `algo_*` over all instances | of the best performance per instance | of the `selection1` algorithm |
| `Probability_of_good` | fraction of good instances | 1 | fraction where the `selection1` algorithm is good |
| `Avg_Perf_selected_instances`, `Std_Perf_selected_instances` | of `algo_*` where `y_hat` is true | empty | of the `selection0` algorithm (without the "none" instances) |
| `CV_model_accuracy` | CV accuracy (%) | empty | empty |
| `CV_model_precision`, `CV_model_recall` | CV precision and recall (%) | empty | precision and recall of the selector, MATLAB definition (pythia.py:2006-2016) |
| `BoxConstraint`, `KernelScale` | SVM hyperparameters | empty | empty |

The Selector recall follows the MATLAB definition, which counts as a miss
every instance with some good algorithm that was not recommended; with
several good algorithms per instance it stays close to 50%.

---

## CLOISTER

### `bounds.csv` and `bounds_prunned.csv` (sc)

`Row` (`bnd_pnt_1` … `bnd_pnt_m`), `z_1`, `z_2`. The vertices, in order and
without repeating the first, of a convex polygon in z: the estimated boundary
of the region where instances can exist.

- The boundary is obtained by projecting with A the min/max combinations of
  each processed feature and taking the convex hull.
- `bounds_prunned.csv` uses only the combinations compatible with the
  significant correlations between features (`cloister.p_val`,
  `cloister.c_thres`). It can be equal to `bounds.csv`.
- With more than `cloister.max_features` features (default 20), CLOISTER does
  not enumerate the combinations: it uses the convex hull of the projected
  instances, and both files are equal (cloister.py:190-203).

The loader exposes `IsResult.bounds` and `IsResult.bounds_pruned`, as
`Polygon`.

---

## TRACE

### Footprint schema

Applies to `footprint_<algo>_good.csv`, `footprint_<algo>_best.csv`,
`footprint_space.csv` and `footprint_hard.csv`.

| column | type | content |
|---|---|---|
| `Row` | int | vertex counter, 1..k; **not** an instance label |
| `Part` | int | part of the (multi)polygon, 1..p |
| `Ring` | str | `exterior` or `hole_<j>` (hole j of the part) |
| `Vertex` | int | order of the vertex in the ring, 1..; the first is not repeated at the end |
| `z_1`, `z_2` | float | coordinates |

- Each `Part` has one `exterior` ring and zero or more holes.
- The loader returns one `Polygon` per `Part` (`exterior` and `holes`), with
  the area by the shoelace formula, grouped in a `Footprint` (`polygons`,
  `status`, `file`, `normalized_area`, `normalized_density`, `purity`).
- Missing file = **empty** footprint. The loader sets the status to `empty`
  (never `ok`); to `suspect` when the purity is below `trace.purity`; and to
  `ok` otherwise.
- The footprints are computed on the z of `coordinates_trace.csv`, when it
  exists.

### Files

- **`footprint_<algo>_good.csv`** (sc): region where the algorithm is good
  (`algorithm_bin.csv`), kept only where the purity is ≥ `trace.purity`.
  - With `trace.use_sim=false` (the engine's default) it uses the observed
    performance; with `true`, the PYTHIA predictions.
  - The file name uses a sanitized version of the algorithm name
    (instancespace's `_portable_stems`). The exact name is in
    `run_info.footprint_files`, with `null` for the empty ones.
- **`footprint_<algo>_best.csv`** (sc): the same, for the region where the
  algorithm is the best (`portfolio.csv`, so ties are broken at random here
  too). With `trace.contra` (default), overlaps between the best footprints of
  different algorithms are resolved and removed (trace.py:646-648). The good
  footprints do not go through that step.
- **`footprint_space.csv`** (eng): region of all instances. Its area and
  density are the denominators of the `*_Normalized` columns.
- **`footprint_hard.csv`** (eng): region of the instances that are **not**
  beta-easy (`IsBetaEasy` false), the TRACE "beta footprint".
- The metrics of the last two are in `run_info.special_footprints.<space|hard>`:
  `file`, `area`, `density`, `purity`, `elements` (covered instances),
  `good_elements` and, only in `hard`, `normalized_area` and
  `normalized_density`.

### `footprint_performance.csv` (sc)

`Row` (algorithm), `Area_Good_Normalized`, `Density_Good_Normalized`,
`Purity_Good`, `Area_Best_Normalized`, `Density_Best_Normalized` and
`Purity_Best` (float, **3 decimals**).

- Area and density are normalized by those of the space (`footprint_space`).
- Purity is the fraction of covered instances that are good (or best).
- It is 0 when the footprint is empty.
- The absolute areas and densities are not written.
