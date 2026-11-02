"""ISA engine on top of the ``instancespace`` package (Muñoz et al.).

Runs the full pipeline (PREPROCESSING, PRELIM, SIFTED, PILOT, PYTHIA,
CLOISTER, TRACE) stage by stage on a metadata.csv and writes the folder that
``isaspace.ui.loader_is`` reads:

- everything ``Model.save_to_csv`` writes (coordinates.csv, feature_*.csv,
  algorithm_*.csv, good_algos.csv, beta_easy.csv, portfolio*.csv,
  footprint_<algo>_<good|best>.csv, footprint_performance.csv,
  projection_matrix.csv, bounds*.csv, svm_table.csv);
- ``coordinates.csv`` rewritten with the uncorrected PILOT z and, only when
  jitter is applied, ``coordinates_trace.csv`` with the z TRACE used;
- ``metadata.csv``: byte-for-byte copy of the input metadata (annotations and
  source included) and, if present next to it, ``annotations.json`` (declared
  annotation types, validated before running), ``degenerate_report.csv`` and
  ``feature_info.csv``;
- ``run_options.json``: the effective options, ``dataclasses.asdict`` of
  ``InstanceSpaceOptions`` (``InstanceSpaceOptions.from_dict`` reads it back);
- ``sifted_report.csv``, ``sifted_correlations.csv``, ``sifted_silhouette.csv``
  (``Model.sifted``), ``pilot_r2.csv`` (``Model.pilot.r2``);
- ``pythia_proba.csv`` (pr0_sub and pr0_hat), ``pythia_confusion.csv``
  (cvcmat) and ``pythia_selection.csv`` (selection0 and selection1);
- ``footprint_space.csv`` and ``footprint_hard.csv`` (``Model.trace.space`` and
  ``.hard``), in the same schema as the algorithm footprints;
- ``run_info.json``: versions, timings per stage, number of instances, the
  near-duplicate correction before TRACE, metrics of the space and hard
  footprints, and warnings. It is written last: a folder without it is an
  incomplete run.

The format of every file is in docs/output_format.md.

TRACE robustness: the legacy TRACE alpha shape in instancespace 0.3.0 returns
an empty polygon when the projection has DISTINCT points ~1e-14 apart
(hill-valley: good footprints and space area went to zero); identical points
do no harm, TRACE merges them with np.unique. After PILOT,
``run_instancespace`` counts the pairs closer than ``NEAR_DUPLICATE_THRESHOLD``;
if there are distinct positions that close, it adds to each one normal noise
with standard deviation ``JITTER_SCALE`` and a fixed seed (identical points
get the same shift) and passes that z only to TRACE, with
``run_stage(TraceStage, z=...)``. PYTHIA (which tunes hyperparameters on z and
moves probabilities by up to 0.08 under that perturbation) and CLOISTER (which
does not use z) run without the correction. The runner keeps the override in
the Model, but coordinates.csv is rewritten with the PILOT z; the TRACE z goes
to coordinates_trace.csv. Everything is recorded in
``run_info.json["trace_robustness"]``.

Orientation: PILOT's projection has an arbitrary rotation, so the same kind
of region can land anywhere from one dataset to the next. After the WHOLE
pipeline (so nothing instancespace computes depends on it), the engine rotates
every geometric output with the convention of pyispace's adjust_rotation
(pyispace/pilot.py:97-103, called by train.py:143-150): the centroid of the
instances for which most algorithms are bad goes to 135 degrees, the top left
of the z_1 x z_2 plane. Only a proper rotation (det = +1, no reflection),
about the origin (the PILOT z is centered). Rotated: coordinates.csv,
coordinates_trace.csv, every footprint_*.csv, bounds.csv, bounds_prunned.csv
and projection_matrix.csv. Recorded in ``run_info.json["orientation"]``, with
the R^2 of the number of bad algorithms regressed on (z_1, z_2) as the
strength of the difficulty gradient. ``orient=False`` (CLI ``--no-orient``)
keeps PILOT's orientation.

Upstream compatibility: ``upstream_compat=True`` (CLI ``--upstream-compat``)
turns off everything the engine adds to or changes in instancespace's own
output, so that every file ``Model.save_to_csv`` writes comes out identical to
a plain ``InstanceSpace(metadata, options).build()`` + ``save_to_csv`` on the
same metadata and options (scripts/run_upstream_reference.py, checked by
tests/test_upstream_compat.py): the options are the library defaults
overridden only by ``options`` (no DEFAULT_OPTIONS), no TRACE jitter (the
near-duplicate pairs are still counted), no orientation, and coordinates.csv
is the one save_to_csv wrote. The extra files are still written, from the
same Model, and ``run_info.json["upstream_compat"]`` records the mode.

Paper preprocessing (outside the UI): ``preproc="paper-mlc2018"`` (CLI
``--preproc paper-mlc2018``) replaces instancespace's automatic PRELIM
normalization by the exact transformation of Muñoz, Villanova, Baatar &
Smith-Miles (2018), Mach Learn 107:109-147, Sect. 6.1 (p. 127), for the
metadata of that paper (reference/matilda/ml_classification/): F4 scaled from
its own [min, max] to [-0.99999, 0.99999] and atanh-transformed; Hc, MCX, DNER, SD(nu), F3, L2 and
N1 square-rooted; H(X)max and N4 untouched; the error rate of every algorithm
square-rooted; then everything z-scored (ddof=1, MATLAB's zscore). It forces
``auto.preproc=False``, so PRELIM computes y_bin, beta and the best algorithm
on the raw error rates and leaves x untouched (checked); the transformed x and y
enter at SIFTED through ``run_stage(SiftedStage, x=..., y=...)``, which
instancespace keeps for the stages after it (feature_process.csv and
algorithm_process.csv are the transformed matrices). Recorded in
``run_info.json["preproc"]``. With ``upstream_compat`` the files are no longer
those of plain instancespace, and ``run_info.json["upstream_compat"]`` says so.

Raw-performance Box-Cox (MATLAB 2020): ``raw_perf_boxcox=True`` (CLI
``--raw-perf-boxcox``; off by default) replaces the performance matrix that
PILOT, SIFTED, PYTHIA and CLOISTER use (algorithm_process.csv) by the Box-Cox
and z-score of the RAW performance, as MATILDA's MATLAB code of 2020 does,
instead of instancespace's Box-Cox of the relative performance (algo/best - 1
or 1 - algo/best when ``perf.abs_perf`` is false). Zeros become eps, there is
no shift, lambda maximizes the Box-Cox log-likelihood per algorithm (fmin
from 0), and the z-score uses ddof=1; all fitted on every metadata instance
before PRELIM's subset, like instancespace's own normalization. y_bin, beta
and the best algorithm are untouched. It enters at SIFTED through
``run_stage(SiftedStage, x=..., y=...)``. Recorded in
``run_info.json["perf_boxcox"]``.

Invariant TRACE: ``invariant_trace=True`` (CLI ``--invariant-trace``; off by
default) makes the footprints independent of the linear map PILOT happens to
return. The legacy TRACE works in absolute units of z, so a map of
determinant 1 (which keeps every area) changes the footprints, and two of its
steps are not even invariant to isometries: the alpha-shape ring starts at a
vertex that depends on the orientation and Douglas-Peucker ``simplify`` keeps
the first vertex fixed, and the DBSCAN radius comes from the axis-aligned
bounding box. With the option, the z TRACE uses is (1) centred and whitened
(covariance = identity), (2) rotated by the standard orientation (the bad
centroid at 135 degrees), (3) reflected about the 135-degree line when the
skewness of the coordinate along the 45-degree diagonal is positive (so the
sign is always non-positive; an exact zero is a tie, left as is and recorded,
and a skewness within 2 bootstrap standard errors of zero, the instances
resampled with a fixed seed, is a warning: the mirror is not statistically
determined), (4) its distinct positions closer than 1e-6 (whitened units) are
merged into the mean of their points, no instance removed, because qhull drops
a point 1-2e-8 from another as coplanar and the alpha shape of the whole space
then comes out empty, and (5) rounded to 8 decimals, so that the
floating-point noise of the map never reaches TRACE's point-in-polygon counts;
and TRACE runs with the DBSCAN radius from the minimum-area bounding rectangle
and the rings in canonical form (counter-clockwise, starting at the vertex
farthest from the ring's centroid) before simplify and triangulate. That z
goes to coordinates_trace.csv and the footprints are in its frame; the
post-hoc orientation only touches coordinates.csv and the CLOISTER bounds.
Recorded in ``run_info.json["invariant_trace"]``.

Instance subsets: with ``selvars.fileidx`` (or small scale, or density),
instancespace 0.3.0's PRELIM keeps a subset of the instances but
Model.data.inst_labels keeps every metadata label, and save_to_csv fails. The
engine replaces the labels (and the sources) by PRELIM's before writing and
records it in ``run_info.json["instance_subset"]``.

Command line (used by the UI, isaspace.ui.runner, to run the engine in a
subprocess): see ``main``.

Requires Python 3.12 and the .venv-isa (instancespace 0.3.0); it does not run
in the 3.11 .venv.
"""

import argparse
import copy
import dataclasses
import json
import platform
import shutil
import sys
import time
import traceback
import warnings
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from scipy import optimize, stats
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint, MultiPolygon, Polygon
from shapely.geometry.polygon import orient as orient_polygon
from shapely.ops import triangulate

from instancespace import InstanceSpace
from instancespace.data import metadata as is_metadata
from instancespace.data.model import Footprint, TraceOut, pointwise_covers
from instancespace.data.options import InstanceSpaceOptions
from instancespace.stages.cloister import CloisterStage
from instancespace.stages.pilot import PilotStage
from instancespace.stages.prelim import PrelimStage
from instancespace.stages.preprocessing import PreprocessingStage
from instancespace.stages.pythia import PythiaStage
from instancespace.stages.sifted import SiftedStage
from instancespace.stages.trace import TraceStage
from instancespace.utils.alpha_shape import legacy_alpha_shape

from isaspace.ui.loader_is import declared_type_errors
from isaspace.ui.runner import PREFIX

STAGES = [
    ("PREPROCESSING", PreprocessingStage),
    ("PRELIM", PrelimStage),
    ("SIFTED", SiftedStage),
    ("PILOT", PilotStage),
    ("PYTHIA", PythiaStage),
    ("CLOISTER", CloisterStage),
    ("TRACE", TraceStage),
]

# Default options, with the field names of the instancespace dataclasses (the
# same as run_options.json). Anything not listed here keeps the library
# default, including all of SIFTED (rho=0.1, pval=0.05, k=6, GA).
DEFAULT_OPTIONS = {
    "perf": {
        # algo_* is a performance where HIGHER is better (accuracy or
        # probability of the true class). With False, "good" becomes
        # performance <= epsilon, i.e. the error.
        "max_perf": True,
        # absolute threshold: the instance is good for the algorithm if algo_* >= epsilon
        "abs_perf": True,
        "epsilon": 0.5,
    },
    "trace": {
        # footprints of the observed performance (y_bin and portfolio.csv), not
        # of the PYTHIA predictions; the library default is True
        "use_sim": False,
    },
}

NEAR_DUPLICATE_THRESHOLD = 1e-6   # projection point pairs closer than this
JITTER_SCALE = 1e-6               # std of the normal noise added to those points
JITTER_SEED = 0

# orientation (pyispace adjust_rotation convention)
TARGET_ANGLE_DEG = 135.0     # centroid of the majority-bad instances: top left
WEAK_GRADIENT_R2 = 0.3       # below this the difficulty gradient is weak (same
                             # threshold as the UI's low PILOT r2 warning)
# files whose z_1, z_2 columns are rotated (metadata.csv is never touched: an
# annotation may be called z_1)
ROTATED_FILES = ("coordinates.csv", "coordinates_trace.csv", "bounds.csv", "bounds_prunned.csv")
ROTATED_PATTERNS = ("footprint_*_good.csv", "footprint_*_best.csv", "footprint_space.csv",
                    "footprint_hard.csv")

STATUS_KEPT = "kept"
STATUS_CORRELATION = "dropped_correlation"
STATUS_REDUNDANCY = "dropped_redundancy"
STATUS_PREPROCESSING = "dropped_preprocessing"   # removed before SIFTED
STATUS_UNDETERMINED = "undetermined"             # inconsistent reconstruction

# fixed files the engine writes; only these (and footprint_*) are deleted when
# a folder is rewritten
SAVE_TO_CSV_FILES = (
    "coordinates.csv", "bounds.csv", "bounds_prunned.csv", "feature_raw.csv",
    "feature_process.csv", "algorithm_raw.csv", "algorithm_process.csv",
    "algorithm_bin.csv", "good_algos.csv", "beta_easy.csv", "portfolio.csv",
    "algorithm_svm.csv", "portfolio_svm.csv", "footprint_performance.csv",
    "projection_matrix.csv", "svm_table.csv",
)
EXTRA_FILES = (
    "metadata.csv", "run_options.json", "coordinates_trace.csv",
    "sifted_report.csv", "sifted_correlations.csv", "sifted_silhouette.csv",
    "pilot_r2.csv", "pythia_proba.csv", "pythia_confusion.csv",
    "pythia_selection.csv", "footprint_space.csv", "footprint_hard.csv",
    "run_info.json",
)
# optional files next to the input metadata, copied when present
AUXILIARY = {
    "annotations.json": None,                                     # validated separately
    "degenerate_report.csv": ("feature", "raw_variance", "iqr", "reason"),
    "feature_info.csv": ("feature", "family"),
}
EXTRA_FILES += tuple(AUXILIARY)
# pythia_proba.csv: column <algo> = pr0_sub (default), <algo>_hat = pr0_hat
HAT_SUFFIX = "_hat"
# SiftedStage.evaluate_cluster tries k = 3 .. (features left after correlation) - 1
SILHOUETTE_K_MIN = 3
FOOTPRINT_PATTERNS = (
    "footprint_*_good.csv", "footprint_*_best.csv", "footprint_*_vertices.csv",
    "footprint_*_tetrahedra.csv", "footprint_*_boundary_faces.csv",
)
GENERATED_BY = "isaspace.engine.run_instancespace"

# paper-mlc2018 preprocessing: Muñoz et al. (2018), Mach Learn 107:109-147,
# Sect. 6.1 (p. 127); features by their metadata.csv names, without "feature_"
MLC2018_REFERENCE = ("Muñoz, Villanova, Baatar & Smith-Miles (2018), Instance spaces for "
                     "machine learning classification, Mach Learn 107:109-147, Sect. 6.1, p. 127")
MLC2018_SQRT = (
    "Normalized_Entropy_Class_Attribute",        # Hc
    "Mean_Mutual_Information_Attribute_Class",   # MCX
    "ErrorRate_Decision_Node",                   # DNER
    "WeightedDist_StdDev",                       # SD(nu)
    "Max_Feature_Efficiency_F3",                 # F3
    "Training_Error_Linear_Classifier_L2",       # L2
    "Fraction_Points_Class_Boundary_N1",         # N1
)
MLC2018_ATANH = "Collective_Feature_Efficiency_F4"            # F4
MLC2018_IDENTITY = (
    "Max_Normalized_Entropy_attributes",         # H(X)max
    "Nonlinearity_Nearest_Neighbor_Classifier_N4",   # N4
)
MLC2018_ATANH_BOUND = 0.99999
ZSCORE_DDOF = 1       # MATLAB's zscore; with ddof=1 the paper's PILOT error is reproduced


# --------------------------------------------------------------------------- #
# options and metadata
# --------------------------------------------------------------------------- #
def _key(name):
    """Normalized form of an option key: 'MaxPerf', 'max_perf' -> 'maxperf'."""
    return str(name).casefold().replace("_", "")


def build_options(options=None, upstream_compat=False):
    """InstanceSpaceOptions from DEFAULT_OPTIONS overridden by `options`.

    `options` is a dict per group ({"trace": {"use_sim": True}}), with the
    names of run_options.json or those of the MATLAB options.json (MaxPerf,
    usesim, PI); a user key replaces the equivalent default key. A ready
    InstanceSpaceOptions is returned unchanged. With `upstream_compat`, the
    base is the library's defaults instead of DEFAULT_OPTIONS (`options` read
    exactly as instancespace's from_json_file reads it).
    """
    if isinstance(options, InstanceSpaceOptions):
        return options
    if upstream_compat:
        return InstanceSpaceOptions.from_dict(copy.deepcopy(options or {}))
    merged = copy.deepcopy(DEFAULT_OPTIONS)
    for group, values in (options or {}).items():
        base = merged.get(group)
        if isinstance(values, dict) and isinstance(base, dict):
            new = {_key(k) for k in values}
            base = {k: v for k, v in base.items() if _key(k) not in new}
            merged[group] = {**base, **values}
        else:
            merged[group] = copy.deepcopy(values)
    return InstanceSpaceOptions.from_dict(merged)


def _read_metadata(path):
    """from_csv_file returns None on error and only logs; here the error becomes an exception."""
    errors = []
    sink = logger.add(lambda m: errors.append(m.record["message"]), level="ERROR")
    try:
        meta = is_metadata.from_csv_file(path)
    finally:
        logger.remove(sink)
    if meta is None:
        raise ValueError(f"invalid metadata ({path}): " + (" | ".join(errors) or "no detail"))
    return meta


def _read_auxiliary(metadata_path):
    """Validate the auxiliary files next to the metadata; return ({name: path}
    of those present, declared types). An error becomes ValueError before the
    pipeline runs."""
    folder = Path(metadata_path).parent
    present = {n: folder / n for n in AUXILIARY if (folder / n).is_file()}
    for name, required in AUXILIARY.items():
        if name in present and required is not None:
            cols = list(pd.read_csv(present[name], nrows=0).columns)
            missing = [c for c in required if c not in cols]
            if missing:
                raise ValueError(f"{name}: missing columns {missing}")
    types = {}
    if "annotations.json" in present:
        try:
            types = json.loads(present["annotations.json"].read_text())
        except ValueError as exc:
            raise ValueError(f"invalid annotations.json: {exc}") from exc
        errors = declared_type_errors(pd.read_csv(metadata_path), types)
        if errors:
            raise ValueError("annotations.json: " + "; ".join(errors))
    return present, types


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    if isinstance(obj, (tuple, set)):
        return list(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


# --------------------------------------------------------------------------- #
# TRACE robustness
# --------------------------------------------------------------------------- #
def _close_pairs(z, threshold):
    """Pairs (i, j) with Euclidean distance < threshold, and the distances."""
    pairs = cKDTree(z).query_pairs(r=threshold, output_type="ndarray")
    if len(pairs) == 0:
        return np.empty((0, 2), dtype=int), np.empty(0)
    d = np.linalg.norm(z[pairs[:, 0]] - z[pairs[:, 1]], axis=1)
    return pairs[d < threshold], d[d < threshold]


def _min_distance(z):
    d, _ = cKDTree(z).query(z, k=2)
    return float(np.min(d[:, 1]))


def _subset_selection(selvars):
    """Which subset PRELIM keeps, in PRELIM's own order of precedence
    (stages/prelim.py, PrelimStage._filter); None: every instance."""
    if selvars.small_scale_flag:
        return "small_scale"
    if selvars.file_idx_flag:
        return "fileidx"
    if selvars.density_flag:
        return "density"
    return None


def _subset_labels(labels, x, prelim_out):
    """`labels` if they match the rows of `x`, else PRELIM's subset labels."""
    n = int(np.asarray(x).shape[0])
    if len(labels) == n:
        return labels
    kept = getattr(prelim_out, "instlabels", None)
    if kept is None or len(kept) != n:
        raise RuntimeError(f"{len(labels)} instance labels for {n} rows, and PRELIM's "
                           "labels do not match either")
    return kept


def _align_instance_subset(model, prelim_out, selvars):
    """Model whose data.inst_labels (and data.s) are those of the instances PRELIM kept.

    instancespace 0.3.0: when PRELIM keeps a subset of the instances
    (selvars.fileidx, small scale or density), PrelimOutput names the subset's
    labels ``instlabels``, so the stage runner keeps PREPROCESSING's
    ``inst_labels`` and Model.data lists every metadata row against the
    subset's x, y and z; Model.save_to_csv then fails. The labels (and the
    sources, when they do not match either) are replaced by PRELIM's before
    anything is written. Returns (model, record for run_info["instance_subset"]).
    """
    data = model.data
    n = int(np.asarray(data.x).shape[0])
    record = {"selection": _subset_selection(selvars), "n_labels_before": int(len(data.inst_labels)),
              "n_instances": n, "labels_filtered": False}
    if len(data.inst_labels) == n:
        return model, record
    labels = _subset_labels(data.inst_labels, data.x, prelim_out)
    sources = data.s
    if sources is not None and len(sources) != n:
        sources = getattr(prelim_out, "s", None)
        if sources is None or len(sources) != n:
            raise RuntimeError(f"{len(data.s)} instance sources for {n} rows, and PRELIM's "
                               "sources do not match either")
    model = dataclasses.replace(model, data=dataclasses.replace(data, inst_labels=labels, s=sources))
    record.update({
        "labels_filtered": True,
        "reason": "instancespace 0.3.0 keeps every metadata label in Model.data.inst_labels "
                  "when PRELIM keeps a subset (PrelimOutput.instlabels); replaced by PRELIM's "
                  "before writing",
    })
    return model, record


# --------------------------------------------------------------------------- #
# invariant TRACE
# --------------------------------------------------------------------------- #
MIRROR_135 = np.array([[0.0, -1.0], [-1.0, 0.0]])     # reflection about the 135-degree line
DIAGONAL_45 = np.array([1.0, 1.0]) / np.sqrt(2.0)
REFLECTION_TIE = 1e-12
RING_DECIMALS = 12
FRAME_DECIMALS = 8      # the invariant z is rounded: the map's float noise (~1e-15)
                        # must not reach TRACE's point-in-polygon counts
NEAR_DUPLICATE_MERGE_TOLERANCE = 1e-6   # whitened units: distinct positions closer than
                                        # this are merged before the rounding (qhull drops
                                        # a point 1-2e-8 from another as coplanar and the
                                        # alpha shape of the whole space comes out empty)
REFLECTION_BOOTSTRAP_RESAMPLES = 500
REFLECTION_BOOTSTRAP_SEED = 0
REFLECTION_WARNING_RATIO = 2.0          # warn when |skewness| < ratio x bootstrap SE


def whitening(z):
    """(mean, w) with (z - mean) @ w of covariance identity; w the symmetric
    inverse square root of the covariance (ddof 1)."""
    z = np.asarray(z, dtype=float)
    mean = z.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov(z - mean, rowvar=False))
    if np.any(vals <= 0):
        raise ValueError("invariant_trace: the projection is degenerate (singular covariance)")
    return mean, vecs @ np.diag(vals ** -0.5) @ vecs.T


def merge_near_duplicates(z, tolerance):
    """Distinct positions of z closer than `tolerance` (single linkage) replaced
    by the mean of their points; no row is removed. Identical points are not a
    merge (they do not move). Returns (z, record)."""
    z = np.asarray(z, dtype=float)
    positions, inverse = np.unique(z, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    record = {"tolerance": tolerance, "groups": 0, "positions_merged": 0, "points_merged": 0,
              "max_shift": 0.0}
    if len(positions) < 2:
        return z.copy(), record
    pairs = cKDTree(positions).query_pairs(tolerance)
    if not pairs:
        return z.copy(), record
    parent = np.arange(len(positions))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        parent[root(i)] = root(j)
    roots = np.array([root(i) for i in range(len(positions))])
    out = z.copy()
    for r in np.unique(roots):
        members = np.flatnonzero(roots == r)
        if len(members) < 2:
            continue
        rows = np.flatnonzero(np.isin(inverse, members))
        mean = z[rows].mean(axis=0)
        record["max_shift"] = max(record["max_shift"],
                                  float(np.max(np.linalg.norm(z[rows] - mean, axis=1))))
        out[rows] = mean
        record["groups"] += 1
        record["positions_merged"] += int(len(members))
        record["points_merged"] += int(len(rows))
    return out, record


def _oriented_frame(z, y_bin):
    """(z centred, whitened and in the standard orientation; its skewness along
    the 45-degree diagonal; orientation record; whitening mean and matrix)."""
    mean, w = whitening(z)
    zw = (np.asarray(z, dtype=float) - mean) @ w
    rot, orient_info = orientation(zw, y_bin)
    zo = rotate(zw, rot) if rot is not None else zw
    return zo, float(stats.skew(zo @ DIAGONAL_45)), orient_info, mean, w


def reflection_bootstrap(z, y_bin, skew, n_resamples=REFLECTION_BOOTSTRAP_RESAMPLES,
                         seed=REFLECTION_BOOTSTRAP_SEED):
    """Bootstrap of the reflection statistic: the instances are resampled with
    replacement and the whole frame (whitening, orientation, skewness) is
    recomputed. Returns the standard error, |skew| / SE and the fraction of
    resamples whose sign differs from `skew`'s (resamples with a singular
    covariance are skipped and counted)."""
    z = np.asarray(z, dtype=float)
    y_bin = np.asarray(y_bin, dtype=bool)
    rng = np.random.default_rng(seed)
    values, skipped = [], 0
    for _ in range(n_resamples):
        idx = rng.integers(0, len(z), len(z))
        try:
            values.append(_oriented_frame(z[idx], y_bin[idx])[1])
        except ValueError:
            skipped += 1
    values = np.asarray(values, dtype=float)
    se = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
    return {
        "n_resamples": n_resamples, "seed": seed, "skipped": skipped,
        "rule": "instances resampled with replacement, whitening + orientation + skewness "
                "recomputed on each resample; SE = standard deviation of the statistic",
        "se": se,
        "ratio": float(abs(skew) / se) if se and np.isfinite(se) and se > 0 else float("inf"),
        "flip_fraction": float(np.mean(np.sign(values) != np.sign(skew))) if len(values) else float("nan"),
        "warning_ratio": REFLECTION_WARNING_RATIO,
    }


def invariant_frame(z, y_bin):
    """z centred, whitened, in the standard orientation, with the reflection
    fixed by the sign of the skewness along the 45-degree diagonal, the near
    duplicates merged and the coordinates rounded (see "Invariant TRACE" in the
    module docstring). Returns (z, record)."""
    zo, skew, orient_info, mean, w = _oriented_frame(z, y_bin)
    reflected = skew > REFLECTION_TIE
    tie = abs(skew) <= REFLECTION_TIE
    z_ref = rotate(zo, MIRROR_135) if reflected else zo
    z_merged, merge_info = merge_near_duplicates(z_ref, NEAR_DUPLICATE_MERGE_TOLERANCE)
    z_out = np.round(z_merged, FRAME_DECIMALS)
    boot = reflection_bootstrap(z, y_bin, skew)
    if tie:
        warning = "reflection undetermined: the skewness along the diagonal is zero"
    elif boot["ratio"] < REFLECTION_WARNING_RATIO:
        warning = (f"reflection not statistically determined: |skewness| = {abs(skew):.4f} is "
                   f"{boot['ratio']:.2f} bootstrap standard errors from zero (< "
                   f"{REFLECTION_WARNING_RATIO:g}; SE {boot['se']:.4f}, sign flipped in "
                   f"{100 * boot['flip_fraction']:.1f}% of {boot['n_resamples']} resamples): "
                   "another sample of instances could mirror the frame")
    else:
        warning = None
    record = {
        "decimals": FRAME_DECIMALS,
        "whitening": {"mean": mean.tolist(), "matrix": w.tolist(),
                      "rule": "(z - mean) @ w, w the symmetric inverse square root of the "
                              "covariance (ddof 1): covariance of the result = identity"},
        "orientation": {k: orient_info.get(k) for k in ("applied", "angle_deg", "n_instances_bad",
                                                        "gradient_r2", "reason_not_applied")},
        "reflection": {
            "statistic": "skewness of z @ (1, 1)/sqrt(2) after the orientation (odd under the "
                         "mirror about the 135-degree line, which keeps the bad centroid)",
            "rule": f"mirror when the skewness > {REFLECTION_TIE}, so that it is never positive; "
                    f"|skewness| <= {REFLECTION_TIE} is a tie (exact symmetry): no mirror, recorded; "
                    f"|skewness| < {REFLECTION_WARNING_RATIO:g} bootstrap standard errors: warning",
            "value_before": skew, "value_after": float(stats.skew(z_out @ DIAGONAL_45)),
            "applied": bool(reflected), "tie": bool(tie),
            "bootstrap": boot,
        },
        "near_duplicates": {
            **merge_info,
            "rule": "distinct positions closer than the tolerance (whitened units, single "
                    "linkage) take the mean of their points before the rounding; no instance "
                    "is removed; identical points are not counted",
        },
        "warning": warning,
    }
    return z_out, record


def _canonical_ring(coords):
    """Closed ring starting at the vertex farthest from the ring's centroid
    (distances rounded to RING_DECIMALS; a tie keeps the first in ring order)."""
    pts = np.asarray(coords, dtype=float)[:-1]
    if len(pts) == 0:
        return np.asarray(coords, dtype=float)
    d = np.round(np.linalg.norm(pts - pts.mean(axis=0), axis=1), RING_DECIMALS)
    pts = np.roll(pts, -int(np.argmax(d)), axis=0)
    return np.vstack([pts, pts[:1]])


def canonical_polygon(geom):
    """Same geometry with every exterior counter-clockwise, every hole clockwise
    and every ring starting at its canonical vertex, so that operations that
    depend on the vertex order (simplify, triangulate) do not depend on the
    orientation of the plane."""
    if geom is None or geom.is_empty:
        return geom
    parts = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
    out = []
    for part in parts:
        if part.is_empty:
            continue
        part = orient_polygon(part, 1.0)
        out.append(Polygon(_canonical_ring(part.exterior.coords),
                           [_canonical_ring(h.coords) for h in part.interiors]))
    if not out:
        return Polygon()
    return out[0] if len(out) == 1 else MultiPolygon(out)


def isotropic_epsilon(x, k):
    """Daszykowski's DBSCAN radius with the minimum-area bounding rectangle of
    the points in place of the axis-aligned bounding box (the same quantity, in
    the frame that minimizes it): invariant to rotations and reflections.
    Falls back to the stock radius when the rectangle is degenerate."""
    x = np.asarray(x, dtype=float)
    hull = MultiPoint(x).convex_hull
    area = hull.minimum_rotated_rectangle.area if hull.geom_type == "Polygon" else 0.0
    if area <= 0:
        return float(TraceStage.epsilon(x, k))
    m, n = x.shape
    from scipy.special import gamma
    return float((area * k * gamma(0.5 * n + 1) / (m * np.sqrt(np.pi ** n))) ** (1.0 / n))


class InvariantTrace(TraceStage):
    """Legacy TRACE whose DBSCAN radius is isotropic and whose polygons are in
    canonical form before simplify and triangulate (stages/trace.py:1311-1328
    and :1414-1416 otherwise unchanged)."""

    POLYGON_MIN_POINTS = 3
    ALPHA = 2.15
    SIMPLIFY_TOLERANCE = 0.05

    def run_dbscan(self, y_bin, data):          # noqa: D102 (same contract as TraceStage)
        nn = int(max(min(np.ceil(np.sum(y_bin) / 20), 50), 3))
        return TraceStage.dbscan(data, nn, isotropic_epsilon(data, nn))

    def fit_poly(self, polydata, y_bin):        # noqa: D102
        if polydata.shape[0] < self.POLYGON_MIN_POINTS:
            return None
        polygon = canonical_polygon(legacy_alpha_shape(polydata, self.ALPHA))
        polygon = canonical_polygon(polygon.simplify(self.SIMPLIFY_TOLERANCE))
        if not np.all(y_bin):
            if polygon.is_empty:
                return None
            for piece in triangulate(polygon):
                elements = np.sum(pointwise_covers(piece.convex_hull, self.z))
                good_elements = np.sum(pointwise_covers(piece.convex_hull, self.z[y_bin]))
                if elements == 0 or (good_elements / elements) < self.opts.purity:
                    polygon = polygon.difference(piece)
        return polygon


def invariant_trace_footprints(z, y_bin, p, beta, algo_labels, opts, y_hat=None, selection0=None):
    """TRACE's footprints with InvariantTrace on z (already in the invariant
    frame); the labels follow trace.use_sim as in TraceStage._run. Returns a
    TraceOut (space, good, best, hard, summary)."""
    z = np.asarray(z, dtype=float)
    if opts.trace.use_sim:
        labels, portfolio = np.asarray(y_hat, dtype=bool), np.asarray(selection0, dtype=int)
    else:
        labels = np.asarray(y_bin, dtype=bool)
        portfolio = TraceStage._experimental_portfolio_indices(          # noqa: SLF001
            np.asarray(p), n_instances=z.shape[0], n_algorithms=labels.shape[1])
    stage = InvariantTrace(z, labels, portfolio, np.asarray(beta, dtype=bool), list(algo_labels),
                           opts.trace, opts.parallel, opts.general)
    out = stage._trace_legacy()                                          # noqa: SLF001
    return TraceOut(space=out.space, good=list(out.good), best=list(out.best), hard=out.hard,
                    summary=out.trace_summary)


def _fix_near_duplicates(z, labels, apply):
    """Count the near-duplicate pairs of z and, if `apply`, separate them.

    IDENTICAL points are not perturbed: TRACE merges them with np.unique before
    the alpha shape and they do not cause the degeneracy. Separating them
    creates exactly distinct positions ~1e-7 apart, and in blood-transfusion
    (822 identical pairs) that zeroed the six good footprints. The jitter is
    for DISTINCT positions closer than the threshold; the identical points of
    a position get the same shift and remain identical.

    Returns (corrected z or None, record for run_info["trace_robustness"]).
    """
    z = np.asarray(z, dtype=float)
    pairs, d = _close_pairs(z, NEAR_DUPLICATE_THRESHOLD)
    positions, inv = np.unique(z, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    position_pairs, _ = _close_pairs(positions, NEAR_DUPLICATE_THRESHOLD)
    record = {
        "threshold": NEAR_DUPLICATE_THRESHOLD,
        "near_duplicate_pairs": int(len(pairs)),
        "identical_pairs": int(np.sum(d == 0)),
        "distinct_close_pairs": int(len(position_pairs)),
        "min_distance_distinct_before": (_min_distance(positions)
                                         if len(positions) > 1 else None),
        "rule": "jitter only on distinct positions closer than the threshold; identical "
                "points are not separated (TRACE merges them with np.unique)",
        "jitter_applied": False,
    }
    if len(position_pairs) == 0:
        return None, record
    if not apply:
        record["reason_no_jitter"] = "fix_near_duplicates=False"
        return None, record

    idx = np.unique(position_pairs.ravel())
    rng = np.random.default_rng(JITTER_SEED)
    shift = np.zeros_like(positions)
    shift[idx] = rng.normal(scale=JITTER_SCALE, size=(idx.size, z.shape[1]))
    z_fixed = z + shift[inv]
    points = np.flatnonzero(np.isin(inv, idx))
    pairs_after, _ = _close_pairs(positions + shift, NEAR_DUPLICATE_THRESHOLD)
    record.update({
        "jitter_applied": True,
        "jitter_scale": JITTER_SCALE,
        "jitter_seed": JITTER_SEED,
        "jitter_distribution": "normal(0, scale) on each coordinate, one draw per position",
        "perturbed_positions": int(idx.size),
        "perturbed_points": int(points.size),
        "perturbed_labels": [str(labels[i]) for i in points],
        "max_shift": float(np.max(np.linalg.norm(shift[idx], axis=1))),
        "min_distance_distinct_after": _min_distance(positions + shift),
        "distinct_close_pairs_after": int(len(pairs_after)),
        "applied_to": "TRACE only, via run_stage(TraceStage, z=...); coordinates.csv keeps "
                      "the PILOT z and the perturbed z goes to coordinates_trace.csv; PYTHIA "
                      "used the PILOT z and CLOISTER does not use z",
    })
    return z_fixed, record


# --------------------------------------------------------------------------- #
# sifted_report
# --------------------------------------------------------------------------- #
def _correlation_survivors(rho, pval, opts_sifted):
    """Reproduces SiftedStage.select_features_by_performance (sifted.py:774-808).

    Keeps the feature most correlated with each algorithm and every feature
    with |rho| >= sifted.rho and p <= sifted.pval for some algorithm.
    """
    filtered = np.abs(rho)
    filtered[np.isnan(rho) | (pval > opts_sifted.pval)] = 0
    ordered = np.sort(filtered, axis=0)[::-1, :]
    row = np.argsort(-filtered, axis=0)
    keep = np.zeros(rho.shape[0], dtype=bool)
    keep[np.unique(row[0, :])] = True
    keep[np.unique(row[ordered >= opts_sifted.rho])] = True
    return np.where(keep)[0]


def _sifted_report(model, feats_pre, feats_input, opts):
    """One row per input feature; returns (DataFrame, warnings)."""
    s = model.sifted
    algos = list(model.data.algo_labels)
    selvars = [int(i) for i in np.asarray(s.selvars).ravel()]
    warns = []
    if [feats_pre[i] for i in selvars] != list(model.data.feat_labels):
        warns.append("sifted_report: selvars does not reproduce Model.data.feat_labels")

    rho = None if s.rho is None else np.asarray(s.rho, dtype=float)
    pval = None if s.pval is None else np.asarray(s.pval, dtype=float)
    if rho is not None and rho.shape[0] == len(feats_pre) and pval is not None:
        survivors = [int(i) for i in _correlation_survivors(rho, pval, opts.sifted)]
    else:
        survivors = list(range(len(feats_pre)))
        if rho is not None:
            warns.append("sifted_report: rho/pval without one row per feature; "
                         "correlation filter not reconstructed")
    if not set(selvars) <= set(survivors):
        warns.append("sifted_report: kept feature outside the correlation survivors")

    cluster_of = {}
    if s.clust is not None:
        clust = np.asarray(s.clust, dtype=bool)
        if clust.shape[0] != len(survivors):
            warns.append(f"sifted_report: clust has {clust.shape[0]} rows and the "
                         f"correlation reconstruction gave {len(survivors)} features")
        else:
            for pos, i in enumerate(survivors):
                cols = np.flatnonzero(clust[pos])
                if cols.size == 1:
                    cluster_of[i] = int(cols[0]) + 1
    kept_in_cluster = {}
    for i in selvars:
        if i in cluster_of:
            kept_in_cluster.setdefault(cluster_of[i], []).append(feats_pre[i])
    for c, fs in kept_in_cluster.items():
        if len(fs) != 1:
            warns.append(f"sifted_report: cluster {c} with {len(fs)} kept features")

    rows = []
    for f in feats_input:
        rec = {"feature": f, "status": None, "rho": np.nan, "rho_algo": None,
               "pval": np.nan, "n_algos_sig": np.nan, "cluster": None, "kept_instead": None}
        if f not in feats_pre:
            rec["status"] = STATUS_PREPROCESSING
            rows.append(rec)
            continue
        i = feats_pre.index(f)
        if rho is not None and rho.shape[0] == len(feats_pre) and np.isfinite(rho[i]).any():
            j = int(np.nanargmax(np.abs(rho[i])))
            rec["rho"], rec["rho_algo"] = float(rho[i, j]), algos[j]
            if pval is not None:
                rec["pval"] = float(pval[i, j])
                sig = (np.abs(rho[i]) >= opts.sifted.rho) & (pval[i] <= opts.sifted.pval)
                rec["n_algos_sig"] = int(np.sum(sig))
        rec["cluster"] = cluster_of.get(i)
        if i in selvars:
            rec["status"] = STATUS_KEPT
        elif i not in survivors:
            rec["status"] = STATUS_CORRELATION
        elif i in cluster_of:
            rec["status"] = STATUS_REDUNDANCY
            rec["kept_instead"] = ";".join(kept_in_cluster.get(cluster_of[i], [])) or None
        else:
            rec["status"] = STATUS_UNDETERMINED
            warns.append(f"sifted_report: reason for dropping {f} not reconstructed")
        rows.append(rec)
    df = pd.DataFrame(rows)
    df["cluster"] = df["cluster"].astype("Int64")
    df["n_algos_sig"] = df["n_algos_sig"].astype("Int64")
    return df, warns


# --------------------------------------------------------------------------- #
# per-instance files
# --------------------------------------------------------------------------- #
def _good_rule(perf):
    """Text of the PRELIM y_bin rule (prelim.py:120-170) for these options."""
    eps = perf.epsilon
    if perf.max_perf:
        return (f"good = algo_* >= {eps}" if perf.abs_perf
                else f"good = 1 - algo_*/best <= {eps}")
    return (f"good = algo_* <= {eps}" if perf.abs_perf
            else f"good = algo_*/best - 1 <= {eps}")


def _per_instance(values, labels, columns):
    """Same layout as instancespace's _write_array_to_csv: index Row = label."""
    return pd.DataFrame(np.asarray(values), columns=columns,
                        index=pd.Index([str(x) for x in labels], name="Row"))


def _write_coordinates(outdir, labels, z_pilot, z_trace):
    """coordinates.csv with the PILOT z; coordinates_trace.csv only if jitter was applied."""
    cols = [f"z_{i}" for i in range(1, z_pilot.shape[1] + 1)]
    _per_instance(z_pilot, labels, cols).to_csv(outdir / "coordinates.csv")
    if z_trace is not None:
        _per_instance(z_trace, labels, cols).to_csv(outdir / "coordinates_trace.csv")


def _write_pythia(outdir, model, algos, labels):
    """pythia_proba.csv, pythia_confusion.csv and pythia_selection.csv.

    Returns (dict for run_info["pythia"], warnings)."""
    p = model.pythia
    sub = np.asarray(p.pr0_sub, dtype=float)
    hat = np.asarray(p.pr0_hat, dtype=float)
    pd.concat([
        _per_instance(sub, labels, algos),
        _per_instance(hat, labels, [f"{a}{HAT_SUFFIX}" for a in algos]),
    ], axis=1).to_csv(outdir / "pythia_proba.csv")

    # training cvcmat (pythia.py:861-868): [tn, fp, fn, tp] of y_bin against
    # y_sub. The evaluation path (pythia.py:515) uses another order, so the
    # order is checked against the Model's own accuracy/precision/recall.
    cm = np.asarray(p.cvcmat, dtype=float)
    conf = pd.DataFrame(cm, columns=["tn", "fp", "fn", "tp"],
                        index=pd.Index(algos, name="Algorithm")).astype(int)
    warns = []
    n = conf.sum(axis=1).replace(0, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        computed = {
            "accuracy": ((conf.tp + conf.tn) / n).to_numpy(),
            "precision": (conf.tp / (conf.tp + conf.fp)).to_numpy(),
            "recall": (conf.tp / (conf.tp + conf.fn)).to_numpy(),
        }
    for name, values in computed.items():
        ref = np.asarray(getattr(p, name), dtype=float)
        ok = np.isclose(values, ref, equal_nan=True) | (np.isnan(values) & (ref == 0))
        if not ok.all():
            warns.append(f"pythia_confusion: {name} recomputed from the matrix does not "
                         f"match Model.pythia.{name}")
    conf.to_csv(outdir / "pythia_confusion.csv")

    def name_of(i):
        return algos[i] if 0 <= int(i) < len(algos) else None

    sel0 = np.asarray(p.selection0).ravel()
    sel1 = np.asarray(p.selection1).ravel()
    pd.DataFrame({"selection0": [name_of(i) for i in sel0], "selection1": [name_of(i) for i in sel1]},
                 index=pd.Index([str(x) for x in labels], name="Row")
                 ).to_csv(outdir / "pythia_selection.csv")

    y_hat = np.asarray(p.y_hat, dtype=bool)
    info = {
        "instance_algorithm_pairs": int(y_hat.size),
        "y_hat_disagrees_with_pr0_hat": int(np.sum(y_hat != (hat < 0.5))),
        "selection0_none": int(np.sum(sel0 < 0)),
        "selection1_differs_from_selection0": int(np.sum(sel0 != sel1)),
    }
    return info, warns


def _write_pilot_r2(outdir, model):
    """R^2 of each column of [x, y] against the reconstruction z B' (pilot.py:478)."""
    feats = [str(f) for f in model.data.feat_labels]
    algos = [str(a) for a in model.data.algo_labels]
    r2 = np.asarray(model.pilot.r2, dtype=float).ravel()
    warns = []
    if len(r2) != len(feats) + len(algos):
        warns.append(f"pilot_r2: {len(r2)} values for {len(feats)} features + {len(algos)} algorithms")
    names = (feats + algos)[:len(r2)]
    kinds = (["feature"] * len(feats) + ["algorithm"] * len(algos))[:len(r2)]
    pd.DataFrame({"variable": names, "kind": kinds, "r2": r2[:len(names)]}).to_csv(
        outdir / "pilot_r2.csv", index=False)
    return warns


def _write_sifted_extras(outdir, model, feats_pre, opts):
    """sifted_correlations.csv (long format) and sifted_silhouette.csv."""
    s = model.sifted
    algos = [str(a) for a in model.data.algo_labels]
    warns = []
    rows = []
    if s.rho is not None:
        rho = np.asarray(s.rho, dtype=float)
        pval = None if s.pval is None else np.asarray(s.pval, dtype=float)
        if rho.shape != (len(feats_pre), len(algos)):
            warns.append(f"sifted_correlations: rho {rho.shape} is not features x algorithms")
        else:
            for i, f in enumerate(feats_pre):
                for j, a in enumerate(algos):
                    rows.append((f, a, rho[i, j], np.nan if pval is None else pval[i, j]))
    pd.DataFrame(rows, columns=["feature", "algorithm", "rho", "pval"]).to_csv(
        outdir / "sifted_correlations.csv", index=False)

    sil = pd.DataFrame(columns=["k", "silhouette", "used", "best"])
    if s.silhouette_scores:
        v = np.asarray(s.silhouette_scores, dtype=float)
        ks = np.arange(SILHOUETTE_K_MIN, SILHOUETTE_K_MIN + len(v))
        sil = pd.DataFrame({"k": ks, "silhouette": v, "used": ks == opts.sifted.k,
                            "best": np.arange(len(v)) == int(np.nanargmax(v))})
        if s.clust is not None and len(v) != np.asarray(s.clust).shape[0] - SILHOUETTE_K_MIN:
            warns.append("sifted_silhouette: number of k tried does not match clust")
        if opts.sifted.k not in ks:
            warns.append(f"sifted_silhouette: k used ({opts.sifted.k}) outside the k tried")
    sil.to_csv(outdir / "sifted_silhouette.csv", index=False)
    return warns


def _write_special_footprint(outdir, name, fp, space):
    """footprint_<name>.csv in the schema of the others (only if not empty) and metrics."""
    from instancespace._serialisers import _footprint_boundary_frame

    polygon = None if fp is None else fp.polygon
    record = {
        "file": None,
        "area": float(getattr(fp, "area", 0) or 0),
        "density": float(getattr(fp, "density", 0) or 0),
        "purity": float(getattr(fp, "purity", 0) or 0),
        "elements": int(getattr(fp, "elements", 0) or 0),
        "good_elements": int(getattr(fp, "good_elements", 0) or 0),
    }
    if space is not None:
        record["normalized_area"] = record["area"] / space["area"] if space["area"] else 0.0
        record["normalized_density"] = (record["density"] / space["density"]
                                        if space["density"] else 0.0)
    if polygon is not None and hasattr(polygon, "is_empty") and not polygon.is_empty:
        _footprint_boundary_frame(polygon).to_csv(outdir / f"footprint_{name}.csv", index=False)
        record["file"] = f"footprint_{name}.csv"
    return record


# --------------------------------------------------------------------------- #
# orientation
# --------------------------------------------------------------------------- #
def rotation_matrix(theta):
    """Proper 2D rotation (det = +1) by `theta` radians, counterclockwise."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def rotate(z, rot):
    """Rows of z (n, 2) rotated by `rot`, element by element: the same point
    gives bit-identical results in every file (a matrix product could round
    differently depending on the array)."""
    z = np.asarray(z, dtype=float)
    return np.column_stack([rot[0, 0] * z[:, 0] + rot[0, 1] * z[:, 1],
                            rot[1, 0] * z[:, 0] + rot[1, 1] * z[:, 1]])


def orientation(z, y_bin):
    """Rotation of pyispace's adjust_rotation on generic metadata.

    pyispace (train.py:143-150, pilot.py:97-103): an instance is "bad" when the
    mode of its row of Ybin is 0, i.e. at least half of the algorithms are bad
    (scipy.stats.mode breaks a tie towards 0); the centroid of those instances,
    seen from the origin, is rotated to 135 degrees. Here the same rule is
    written with the number of bad algorithms, n_bad = n_algos - good_algos:
    bad instance <=> n_bad >= n_algos / 2. Differences: no rotation when every
    instance is bad (the centroid of all instances is the origin, the direction
    is undefined; pyispace would rotate by noise), and the strength of the
    gradient is measured (R^2 of n_bad on z_1, z_2, a linear regression, which
    does not depend on the rotation).

    Returns (2x2 rotation or None, record for run_info["orientation"]).
    """
    z = np.asarray(z, dtype=float)
    good = np.asarray(y_bin, dtype=bool)
    n_algos = good.shape[1]
    n_bad = n_algos - good.sum(axis=1)
    bad = n_bad >= n_algos / 2
    design = np.column_stack([np.ones(len(z)), z])
    coef, *_ = np.linalg.lstsq(design, n_bad.astype(float), rcond=None)
    resid = n_bad - design @ coef
    total = ((n_bad - n_bad.mean()) ** 2).sum()
    r2 = float(1 - (resid ** 2).sum() / total) if total > 0 else 0.0
    record = {
        "enabled": True,
        "applied": False,
        "convention": "pyispace adjust_rotation: the centroid of the instances where most "
                      "algorithms are bad goes to 135 degrees (top left); proper rotation "
                      "about the origin, no reflection",
        "bad_instance_rule": "n_bad_algos >= n_algos / 2 (mode of the good/bad row is bad; "
                             "a tie counts as bad)",
        "target_angle_deg": TARGET_ANGLE_DEG,
        "n_instances_bad": int(bad.sum()),
        "gradient_r2": r2,
        "weak_gradient_r2_threshold": WEAK_GRADIENT_R2,
        "weak_gradient": r2 < WEAK_GRADIENT_R2,
        "warning": None,
    }
    if not bad.any() or bad.all():
        record["reason_not_applied"] = ("no instance has most algorithms bad" if not bad.any()
                                        else "every instance has most algorithms bad")
        return None, record
    centroid = z[bad].mean(axis=0)
    theta = np.radians(TARGET_ANGLE_DEG) - np.arctan2(centroid[1], centroid[0])
    theta = float(np.arctan2(np.sin(theta), np.cos(theta)))       # in (-pi, pi]
    rot = rotation_matrix(theta)
    grad = rot @ coef[1:]
    rms = float(np.sqrt((z ** 2).sum(axis=1).mean()))
    record.update({
        "applied": True,
        "angle_deg": float(np.degrees(theta)),
        "matrix": rot.tolist(),
        "determinant": float(np.linalg.det(rot)),
        "centroid_bad_before": centroid.tolist(),
        "centroid_bad_after": (rot @ centroid).tolist(),
        "centroid_bad_distance_over_rms": float(np.linalg.norm(centroid) / rms) if rms else None,
        "gradient_direction_after_deg": float(np.degrees(np.arctan2(grad[1], grad[0]))),
    })
    if record["weak_gradient"]:
        record["warning"] = (f"weak difficulty gradient: the number of bad algorithms depends "
                             f"little on the position in the plane (linear R^2 = {r2:.2f} < "
                             f"{WEAK_GRADIENT_R2}); the hard region is spread and the top-left "
                             "convention says little for this dataset")
    return rot, record


def _rotate_outputs(outdir, rot, projection=None, skip_trace_frame=False):
    """Rewrite the z_1, z_2 columns of the geometric outputs rotated by `rot`,
    and projection_matrix.csv as rot @ A (A at full precision from the Model
    when given, rounded to 4 decimals like instancespace's save_to_csv). With
    `skip_trace_frame` (invariant TRACE) coordinates_trace.csv and the
    footprints stay in their own, already oriented, frame."""
    files = [outdir / f for f in ROTATED_FILES if (outdir / f).is_file()
             and not (skip_trace_frame and f == "coordinates_trace.csv")]
    if not skip_trace_frame:
        for pattern in ROTATED_PATTERNS:
            files += sorted(outdir.glob(pattern))
    for path in files:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        z = df[["z_1", "z_2"]].astype(float).to_numpy()
        zr = rotate(z, rot)
        df["z_1"], df["z_2"] = zr[:, 0], zr[:, 1]
        df.to_csv(path, index=False)
    proj_path = outdir / "projection_matrix.csv"
    if proj_path.is_file():
        proj = pd.read_csv(proj_path, dtype={"Row": str}).set_index("Row")
        a = proj.to_numpy(dtype=float)
        if projection is not None:
            full = np.asarray(projection, dtype=float)
            # use the full-precision A only if it is the one written (same shape
            # and order): the file is it rounded to 4 decimals
            if full.shape == a.shape and np.allclose(np.round(full, 4), a, atol=1e-12):
                a = full
        proj.loc[:, :] = np.round(rot @ a, 4)
        proj.reset_index().to_csv(proj_path, index=False)
    return [p.name for p in files] + (["projection_matrix.csv"] if proj_path.is_file() else [])


# --------------------------------------------------------------------------- #
# paper preprocessing
# --------------------------------------------------------------------------- #
def _zscore(m):
    return (m - m.mean(axis=0)) / m.std(axis=0, ddof=ZSCORE_DDOF)


def preproc_paper_mlc2018(x, y, feat_labels):
    """Transformation of Muñoz et al. (2018), Sect. 6.1, on raw x (features) and
    y (error rates); see "Paper preprocessing" in the module docstring.

    The features must be exactly the paper's ten (MLC2018_* names), with no
    NaN; the square-rooted columns and y must be non-negative. F4 is scaled
    from its own [min, max] (0 and 1.000000119 in the paper's metadata: from the
    theoretical [0, 1] the maximum would pass the bound and atanh give NaN).

    Returns (x, y, record for run_info["preproc"]).
    """
    feats = [str(f) for f in feat_labels]
    expected = set(MLC2018_SQRT) | {MLC2018_ATANH} | set(MLC2018_IDENTITY)
    if set(feats) != expected or len(feats) != len(expected):
        raise ValueError(f"preproc paper-mlc2018 needs exactly the features {sorted(expected)}; "
                         f"got {feats}")
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    if np.isnan(x).any() or np.isnan(y).any():
        raise ValueError("preproc paper-mlc2018: the metadata has NaN (the paper's has none)")
    transform = {}
    for j, f in enumerate(feats):
        if f in MLC2018_SQRT:
            if (x[:, j] < 0).any():
                raise ValueError(f"preproc paper-mlc2018: {f} has negative values (square root)")
            x[:, j] = np.sqrt(x[:, j])
            transform[f] = "sqrt"
        elif f == MLC2018_ATANH:
            lo, hi = float(x[:, j].min()), float(x[:, j].max())
            if hi <= lo:
                raise ValueError(f"preproc paper-mlc2018: {f} is constant")
            scaled = -MLC2018_ATANH_BOUND + 2 * MLC2018_ATANH_BOUND * (x[:, j] - lo) / (hi - lo)
            x[:, j] = np.arctanh(scaled)
            transform[f] = {"transform": "atanh of the column scaled to [-b, b]",
                            "b": MLC2018_ATANH_BOUND, "min": lo, "max": hi}
        else:
            transform[f] = "none"
    if (y < 0).any():
        raise ValueError("preproc paper-mlc2018: negative error rates (square root)")
    y = np.sqrt(y)
    record = {
        "mode": "paper-mlc2018",
        "reference": MLC2018_REFERENCE,
        "features": transform,
        "algorithms": "sqrt",
        "then": f"z-score of every column (ddof={ZSCORE_DDOF})",
        "zscore_ddof": ZSCORE_DDOF,
    }
    return _zscore(x), _zscore(y), record


PREPROC_MODES = {"paper-mlc2018": preproc_paper_mlc2018}


def boxcox_raw_performance(y):
    """Box-Cox and z-score of the raw performance, as MATILDA's MATLAB PRELIM of 2020.

    Zeros become eps and there is no shift; lambda per column maximizes the
    Box-Cox log-likelihood (Nelder-Mead from 0, as instancespace's
    boxcox_fmin and MATLAB's fminsearch); the z-score uses ddof=1. NaN cells
    stay NaN. Returns (normalized y, record for run_info["perf_boxcox"]).
    """
    y = np.array(y, dtype=float)
    if np.any(y < 0):
        raise ValueError("raw_perf_boxcox: the Box-Cox of the raw performance needs values >= 0")
    eps = np.finfo(float).eps
    zeros = y == 0
    y[zeros] = eps
    out = np.full_like(y, np.nan)
    lambdas, mus, sigmas = [], [], []
    for j in range(y.shape[1]):
        valid = ~np.isnan(y[:, j])
        col = y[valid, j]
        lam = float(optimize.fmin(lambda v, c=col: -stats.boxcox_llf(v[0], c), 0.0, disp=False)[0])
        transformed = stats.boxcox(col, lam)
        mu, sigma = float(np.mean(transformed)), float(np.std(transformed, ddof=1))
        out[valid, j] = (transformed - mu) / sigma
        lambdas.append(lam)
        mus.append(mu)
        sigmas.append(sigma)
    record = {
        "mode": "raw (MATLAB 2020)",
        "rule": "zscore(boxcox(algo_*, lambda)) with algo_* == 0 replaced by eps, no shift",
        "zeros_replaced_by_eps": int(zeros.sum()),
        "fitted_on_instances": int(y.shape[0]),
        "lambda": lambdas, "mu": mus, "sigma": sigmas,
    }
    return out, record


# --------------------------------------------------------------------------- #
# output folder
# --------------------------------------------------------------------------- #
def _engine_files(outdir):
    owned = [p for p in outdir.iterdir() if p.name in SAVE_TO_CSV_FILES + EXTRA_FILES]
    for pattern in FOOTPRINT_PATTERNS:
        owned += list(outdir.glob(pattern))
    return owned


def _check_folder(outdir, metadata_path):
    """Before running, refuse the input metadata's folder and a folder with
    files of the same names but no run_info.json from the engine (output of
    another tool, e.g. resultados/isa/<name>/ from pyispace)."""
    if not outdir.exists():
        return
    if not outdir.is_dir():
        raise NotADirectoryError(f"{outdir} exists and is not a folder")
    target_meta = outdir / "metadata.csv"
    if target_meta.exists() and target_meta.samefile(metadata_path):
        raise ValueError(f"outdir {outdir} is the input metadata's folder; use another folder")
    if not _engine_files(outdir):
        return
    try:
        owner = json.loads((outdir / "run_info.json").read_text()).get("generated_by") == GENERATED_BY
    except (OSError, ValueError):
        owner = False
    if not owner:
        raise ValueError(f"{outdir} has files that did not come from {GENERATED_BY}; "
                         "use a new folder")


def _clean_folder(outdir):
    """Create the folder and delete only the files the engine writes (a
    footprint that is empty in this run must not remain from the previous one)."""
    outdir.mkdir(parents=True, exist_ok=True)
    for p in _engine_files(outdir):
        p.unlink()


def _footprint_files(outdir, algo_labels):
    """{algo: {"good": file name or None, "best": ...}} as written.

    save_to_csv names the files with _portable_stems (invalid characters
    become "_", long names are truncated); the loader uses this map instead of
    guessing.
    """
    try:
        from instancespace._serialisers import _portable_stems
        stems = _portable_stems(list(algo_labels), "algorithm")
    except ImportError:
        stems = list(algo_labels)
    out = {}
    for algo, stem in zip(algo_labels, stems):
        out[str(algo)] = {
            kind: (f"footprint_{stem}_{kind}.csv"
                   if (outdir / f"footprint_{stem}_{kind}.csv").is_file() else None)
            for kind in ("good", "best")
        }
    return out


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
def run_instancespace(metadata_path, outdir, options=None, progress=None, *,
                      fix_near_duplicates=True, orient=True, upstream_compat=False,
                      preproc=None, raw_perf_boxcox=False, invariant_trace=False):
    """Run instancespace on `metadata_path` and write the folder `outdir`.

    Parameters
    ----------
    metadata_path : metadata.csv with ``instances``, optional ``source``,
        ``feature_*``, ``algo_*`` and any other columns (annotations, which
        instancespace ignores and the copy in outdir/metadata.csv keeps).
    outdir : output folder; created if needed. In a folder from a previous
        engine run only the engine's files are deleted; a folder with files
        from another origin is refused.
    options : dict per group overriding DEFAULT_OPTIONS (see build_options)
        or a ready InstanceSpaceOptions.
    progress : callable(stage_name) called BEFORE each stage, with
        "PREPROCESSING", "PRELIM", "SIFTED", "PILOT", "PYTHIA", "CLOISTER" and
        "TRACE", in that order.
    fix_near_duplicates : if False, only count the near-duplicate pairs of the
        projection and do not apply the jitter (for comparison).
    orient : standard orientation (see "Orientation" in the module docstring),
        applied after the whole pipeline; False keeps PILOT's orientation.
    upstream_compat : the files of save_to_csv identical to plain instancespace
        (see "Upstream compatibility" in the module docstring); overrides
        `fix_near_duplicates` and `orient` (both off).
    preproc : None (instancespace's PRELIM) or a key of PREPROC_MODES
        ("paper-mlc2018"; see "Paper preprocessing" in the module docstring);
        forces auto.preproc=False.
    raw_perf_boxcox : Box-Cox of the raw performance instead of the relative one
        (see "Raw-performance Box-Cox" in the module docstring); needs
        auto.preproc and norm.flag, and excludes `preproc`.
    invariant_trace : footprints independent of the linear map of the
        projection (see "Invariant TRACE" in the module docstring): TRACE runs
        on the whitened, oriented, reflection-fixed z with the isotropic DBSCAN
        radius and canonical rings; that z goes to coordinates_trace.csv.

    Returns the dict written to run_info.json. A failing stage becomes a
    RuntimeError naming the stage; the output folder is only touched after
    every stage has finished.
    """
    metadata_path = Path(metadata_path)
    outdir = Path(outdir)
    t_start = time.perf_counter()
    _check_folder(outdir, metadata_path)
    opts = build_options(options, upstream_compat)
    if upstream_compat:
        fix_near_duplicates = orient = False
    preproc_info = {"mode": None}
    perf_boxcox_info = {"mode": "instancespace"}
    if raw_perf_boxcox:
        if preproc is not None:
            raise ValueError("raw_perf_boxcox and preproc both replace the performance matrix")
        if not (opts.auto.preproc and opts.norm.flag):
            raise ValueError("raw_perf_boxcox needs auto.preproc and norm.flag")
    if preproc is not None:
        if preproc not in PREPROC_MODES:
            raise ValueError(f"unknown preproc {preproc!r}; options: {sorted(PREPROC_MODES)}")
        preproc_info = {"mode": preproc, "auto_preproc_requested": bool(opts.auto.preproc)}
        opts = dataclasses.replace(opts, auto=dataclasses.replace(opts.auto, preproc=False))
    meta = _read_metadata(metadata_path)
    auxiliary, declared_types = _read_auxiliary(metadata_path)
    feats_input = [str(f) for f in meta.feature_names]
    algo_names = [str(a) for a in meta.algorithm_names]
    clash = sorted(a for a in algo_names if a.endswith(HAT_SUFFIX) and a[:-len(HAT_SUFFIX)] in algo_names)
    if clash:
        raise ValueError(f"algorithms {clash} clash with the <algo>{HAT_SUFFIX} columns of "
                         "pythia_proba.csv; rename them in the metadata")

    timings, is_warnings, robustness = {}, [], {}
    feats_pre = list(feats_input)
    labels_z = [str(x) for x in meta.instance_labels]
    sink = logger.add(lambda m: is_warnings.append(m.record["message"]), level="WARNING")
    isp = InstanceSpace(meta, opts)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            z_fixed = z_pilot = preproc_xy = prelim_out = preprocessing_out = None
            invariant_info = {"enabled": False}
            for name, stage in STAGES:
                if progress is not None:
                    progress(name)
                extra = {"z": z_fixed} if name == "TRACE" and z_fixed is not None else {}
                if name == "SIFTED" and preproc_xy is not None:
                    extra = {"x": preproc_xy[0], "y": preproc_xy[1]}
                t0 = time.perf_counter()
                try:
                    out = isp.run_stage(stage, **extra)
                except Exception as exc:
                    raise RuntimeError(f"instancespace failed in stage {name}: {exc}") from exc
                timings[name] = round(time.perf_counter() - t0, 3)
                if name == "PRELIM":
                    prelim_out = out
                if name == "PRELIM" and raw_perf_boxcox:
                    # fitted on every metadata instance, then PRELIM's subset
                    y_all, perf_boxcox_info = boxcox_raw_performance(preprocessing_out.y)
                    kept = _subset_labels(preprocessing_out.inst_labels, out.x, out)
                    rows = pd.Index([str(v) for v in preprocessing_out.inst_labels]).get_indexer(
                        [str(v) for v in kept])
                    if np.any(rows < 0):
                        raise RuntimeError("raw_perf_boxcox: PRELIM kept unknown instances")
                    preproc_xy = (np.asarray(out.x, dtype=float), y_all[rows])
                    perf_boxcox_info["applied_to"] = (
                        "y entering SIFTED (run_stage(SiftedStage, x=..., y=...)), with PRELIM's x")
                if name == "PREPROCESSING":
                    preprocessing_out = out
                    feats_pre = [str(f) for f in out.feat_labels]
                elif name == "PRELIM" and preproc is not None:
                    # auto.preproc=False: no clipping or Box-Cox of x (y is replaced
                    # from the raw error rates whatever PRELIM did with it)
                    if not np.array_equal(out.x, out.x_raw, equal_nan=True):
                        raise RuntimeError("preproc: PRELIM changed x with auto.preproc=False")
                    x_pp, y_pp, record = PREPROC_MODES[preproc](out.x_raw, out.y_raw, feats_pre)
                    preproc_xy = (x_pp, y_pp)
                    preproc_info.update(record)
                    preproc_info["applied_to"] = (
                        "x and y entering SIFTED (run_stage(SiftedStage, x=..., y=...)); "
                        "PRELIM's y_bin, beta and best algorithm come from the raw error rates")
                elif name == "SIFTED":
                    # labels aligned with the rows of x (and of the PILOT z); with a
                    # subset of the instances SIFTED passes every metadata label on
                    # (see _align_instance_subset), PRELIM has the subset's
                    labels_z = [str(x) for x in _subset_labels(out.inst_labels, out.x, prelim_out)]
                elif name == "PILOT":
                    z_pilot = np.array(out.z, dtype=float)
                    t0 = time.perf_counter()
                    z_fixed, robustness = _fix_near_duplicates(out.z, labels_z, fix_near_duplicates)
                    if upstream_compat and "reason_no_jitter" in robustness:
                        robustness["reason_no_jitter"] = "upstream_compat"
                    timings["near_duplicate_check"] = round(time.perf_counter() - t0, 3)
                    if invariant_trace:
                        # the z TRACE uses (coordinates_trace.csv): PILOT's z, jittered
                        # if that was the case, in the invariant frame
                        z_fixed, invariant_info = invariant_frame(
                            z_pilot if z_fixed is None else z_fixed,
                            np.asarray(prelim_out.y_bin, dtype=bool))
                        invariant_info["enabled"] = True
            model = isp.model
    finally:
        logger.remove(sink)
        isp.close()
    timings["build_total"] = round(time.perf_counter() - t_start, 3)
    model, subset_info = _align_instance_subset(model, prelim_out, opts.selvars)
    if invariant_trace:
        # the stock TRACE ran on the same z (the stage runner only accepts its own
        # stages); its footprints are replaced by InvariantTrace's
        t0 = time.perf_counter()
        trace_out = invariant_trace_footprints(
            z_fixed, model.data.y_bin, model.data.p, model.data.beta, model.data.algo_labels, opts,
            y_hat=getattr(model.pythia, "y_hat", None), selection0=getattr(model.pythia, "selection0", None))
        model = dataclasses.replace(model, trace=trace_out)
        timings["TRACE_invariant"] = round(time.perf_counter() - t0, 3)
        invariant_info["trace"] = {
            "dbscan_radius": "Daszykowski's formula with the area of the minimum-area bounding "
                             "rectangle instead of the axis-aligned bounding box",
            "rings": "counter-clockwise, starting at the vertex farthest from the ring centroid, "
                     "before simplify and triangulate",
            "replaces": "the stock TRACE output of the same z (summary, footprints, space, hard)",
        }

    # ------------------------------------------------------------- writing
    t0 = time.perf_counter()
    _check_folder(outdir, metadata_path)
    _clean_folder(outdir)
    model.save_to_csv(outdir)
    algos = [str(a) for a in model.data.algo_labels]
    labels = [str(x) for x in model.data.inst_labels]
    if not upstream_compat:
        _write_coordinates(outdir, labels, z_pilot, z_fixed)
    shutil.copyfile(metadata_path, outdir / "metadata.csv")
    for name, source in auxiliary.items():
        shutil.copyfile(source, outdir / name)
    (outdir / "run_options.json").write_text(
        json.dumps(dataclasses.asdict(opts), indent=2, default=_json_default)
    )
    report, warns = _sifted_report(model, feats_pre, feats_input, opts)
    report.to_csv(outdir / "sifted_report.csv", index=False)
    warns += _write_sifted_extras(outdir, model, feats_pre, opts)
    warns += _write_pilot_r2(outdir, model)
    pythia_info, pythia_warns = _write_pythia(outdir, model, algos, labels)
    warns += pythia_warns
    space = _write_special_footprint(outdir, "space", model.trace.space, None)
    special = {
        "space": space,
        "hard": _write_special_footprint(outdir, "hard", model.trace.hard, space),
    }
    # orientation: after everything, only on the geometric outputs
    coords = pd.read_csv(outdir / "coordinates.csv", dtype={"Row": str}).set_index("Row")
    good_bin = pd.read_csv(outdir / "algorithm_bin.csv", dtype=str).set_index("Row")
    good_bin = good_bin.reindex(coords.index).apply(lambda s: s.str.strip().str.lower() == "true")
    rot, orient_info = orientation(coords[["z_1", "z_2"]].to_numpy(), good_bin.to_numpy())
    orient_info["enabled"] = bool(orient)
    if orient and rot is not None:
        pilot_a = getattr(model.pilot, "a", None)
        orient_info["rotated_files"] = _rotate_outputs(outdir, rot, pilot_a,
                                                       skip_trace_frame=invariant_trace)
    else:
        orient_info.update({"applied": False, "rotated_files": []})
        if not orient:
            orient_info["reason_not_applied"] = ("disabled (upstream_compat)" if upstream_compat
                                                 else "disabled (orient=False)")
    timings["writing"] = round(time.perf_counter() - t0, 3)

    counts = Counter((w.category.__name__, str(w.message)) for w in caught)
    info = {
        "generated_by": GENERATED_BY,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "instancespace_version": version("instancespace"),
        "python": platform.python_version(),
        "input_metadata": str(metadata_path.resolve()),
        "n_instances_input": int(len(meta.instance_labels)),
        "n_instances": int(len(model.data.inst_labels)),
        "instance_subset": subset_info,
        "n_features_input": len(feats_input),
        "n_features_selected": len(model.data.feat_labels),
        "algorithms": [str(a) for a in model.data.algo_labels],
        "has_source": meta.instance_sources is not None,
        "annotation_types": {
            "file": "annotations.json" if "annotations.json" in auxiliary else None,
            "declared": declared_types,
        },
        "auxiliary_files": sorted(auxiliary),
        "timings_s": timings,
        "trace_robustness": robustness,
        "footprint_files": _footprint_files(outdir, model.data.algo_labels),
        "special_footprints": special,
        "pythia": pythia_info,
        "good_rule": _good_rule(opts.perf),
        "orientation": orient_info,
        "upstream_compat": {
            "enabled": bool(upstream_compat),
            "identical_to": ("InstanceSpace(metadata, options).build() + Model.save_to_csv "
                             "of instancespace, for every file save_to_csv writes"
                             if upstream_compat and preproc is None and not raw_perf_boxcox
                             and not invariant_trace else None),
            "options_base": "instancespace defaults" if upstream_compat else "DEFAULT_OPTIONS",
            **({"not_identical_because": f"preproc {preproc} replaces x and y before SIFTED"}
               if upstream_compat and preproc is not None else {}),
            **({"not_identical_because": "raw_perf_boxcox replaces y before SIFTED"}
               if upstream_compat and raw_perf_boxcox else {}),
            **({"not_identical_because": "invariant_trace replaces the z TRACE uses and TRACE itself"}
               if upstream_compat and invariant_trace else {}),
        },
        "preproc": preproc_info,
        "perf_boxcox": perf_boxcox_info,
        "invariant_trace": invariant_info,
        "files": sorted({p.name for p in _engine_files(outdir)} | {"run_info.json"}),
        "warnings": warns,
        "instancespace_warnings": list(dict.fromkeys(is_warnings)),
        "python_warnings": [
            {"category": c, "message": m, "n": n} for (c, m), n in counts.most_common()
        ],
    }
    (outdir / "run_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False, default=_json_default)
    )
    return info


def main(argv=None):
    """Command line used by the UI (isaspace.ui.runner) to run the engine in a
    subprocess. On standard output, one line "@@isa stage <NAME>" before each
    stage and, at the end, "@@isa ok <outdir>" or "@@isa error <message>"
    (exit code 1); everything else is log.

    python -m isaspace.engine --metadata M.csv --outdir FOLDER [--options JSON] [--no-orient]
                              [--upstream-compat] [--preproc paper-mlc2018] [--raw-perf-boxcox]
                              [--invariant-trace]
    """
    parser = argparse.ArgumentParser(description="Run instancespace on a metadata.csv")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--options", default="{}",
                        help="JSON dict overriding DEFAULT_OPTIONS (the library defaults "
                             "with --upstream-compat)")
    parser.add_argument("--no-orient", action="store_true",
                        help="keep PILOT's orientation (no standard rotation)")
    parser.add_argument("--upstream-compat", action="store_true",
                        help="the files of save_to_csv identical to plain instancespace: "
                             "library default options, no jitter, no rotation")
    parser.add_argument("--preproc", choices=sorted(PREPROC_MODES), default=None,
                        help="replace PRELIM's automatic normalization by a paper's exact "
                             "preprocessing (forces auto.preproc=false); not used by the UI")
    parser.add_argument("--raw-perf-boxcox", action="store_true",
                        help="Box-Cox of the raw performance instead of the relative one, as "
                             "MATILDA's MATLAB code of 2020 (off by default)")
    parser.add_argument("--invariant-trace", action="store_true",
                        help="footprints independent of the linear map of the projection: TRACE "
                             "on the whitened, oriented, reflection-fixed z (off by default)")
    args = parser.parse_args(argv)
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    def signal(text):
        print(f"{PREFIX} {text}", flush=True)

    try:
        run_instancespace(args.metadata, args.outdir, options=json.loads(args.options),
                          progress=lambda stage: signal(f"stage {stage}"),
                          orient=not args.no_orient, upstream_compat=args.upstream_compat,
                          preproc=args.preproc, raw_perf_boxcox=args.raw_perf_boxcox,
                          invariant_trace=args.invariant_trace)
    except Exception as exc:  # noqa: BLE001 -- the message goes to the UI
        traceback.print_exc()
        signal("error " + f"{type(exc).__name__}: {exc}".replace("\n", " "))
        return 1
    signal(f"ok {args.outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
