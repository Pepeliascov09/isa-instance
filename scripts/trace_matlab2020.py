"""Python reading of MATILDA's 2020 TRACE (InstanceSpace commit ff71af7, TRACE.m).

Runs on MATILDA's own coordinates and labels (the regression page's zip) to
see how far TRACE.m explains the page's footprint table. Steps of TRACE.m and
the stand-ins used here:

- TRACEbuild (TRACE.m:105-142): unique points, DBSCAN with
  nn = max(min(ceil(n/20), 100), 3) and the analytic radius (the same
  Daszykowski code instancespace ported: TraceStage.dbscan/epsilon); for each
  cluster, MATLAB's boundary(P, 1), then polyshape(..., 'Simplify', true) and
  rmslivers(5e-2); the union, rmslivers(1e-2), area, elements (isinterior),
  purity. No density or purity threshold: the RHO/PI test is commented out
  (TRACE.m:249-254).
- boundary(P, 1) stand-in: the alpha shape at the smallest radius whose
  triangles cover every point and form one edge-connected region (MATLAB's
  "tightest single-region boundary"), outer ring only (boundary returns one
  boundary). APPROXIMATION: MATLAB's exact alpha and hole handling are not in
  the repository.
- rmslivers stand-in: none (APPROXIMATION).
- TRACEcontra (TRACE.m:144-208): purity of the whole intersection decides
  which footprint loses it; the loser is re-fitted by TRACEtight
  (TRACE.m:210-236) while numtries < 3. Applied to best(i) vs best(j) for
  every pair and to good(i) vs bad(i) (TRACE.m:48-66).
- TRACEsummary (TRACE.m:260-269): area / space area, density / space density.

    .venv-isa/bin/python scripts/trace_matlab2020.py [--zipdir DIR] [--algos adaboost grad_boost]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.spatial import Delaunay
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from instancespace.data.model import pointwise_covers
from instancespace.stages.trace import TraceStage

ROOT = Path(__file__).resolve().parents[1]
ZIPDIR = ROOT / "reference" / "matilda" / "regression" / "matilda_output" / "instancespace-data"


def _circumradii(p, tri):
    a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
    la, lb, lc = (np.linalg.norm(b - c, axis=1), np.linalg.norm(a - c, axis=1),
                  np.linalg.norm(a - b, axis=1))
    area2 = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(area2 > 0, la * lb * lc / (2 * area2), np.inf)


def boundary_one_region(points):
    """Outer ring of the tightest single-region alpha shape covering every point."""
    p = np.unique(points, axis=0)
    if len(p) < 3:
        return None
    tri = Delaunay(p).simplices
    r = _circumradii(p, tri)
    order = np.argsort(r)
    # union-find over triangles sharing an edge, adding triangles by radius
    parent = np.arange(len(tri))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edge_owner, covered = {}, np.zeros(len(p), bool)
    n_cov, n_comp, chosen = 0, 0, None
    for t in order:
        if not np.isfinite(r[t]):
            break
        n_comp += 1
        for v in tri[t]:
            if not covered[v]:
                covered[v], n_cov = True, n_cov + 1
        for e in ((tri[t, 0], tri[t, 1]), (tri[t, 1], tri[t, 2]), (tri[t, 0], tri[t, 2])):
            e = tuple(sorted(e))
            if e in edge_owner:
                ra, rb = find(edge_owner[e]), find(t)
                if ra != rb:
                    parent[ra] = rb
                    n_comp -= 1
            else:
                edge_owner[e] = t
        if n_cov == len(p) and n_comp == 1:
            chosen = r[t]
            break
    if chosen is None:
        return None
    shape = unary_union([Polygon(p[s]) for s in tri[r <= chosen]])
    parts = shape.geoms if isinstance(shape, MultiPolygon) else [shape]
    return unary_union([Polygon(g.exterior) for g in parts]).buffer(0)


class Trace2020:
    def __init__(self, z):
        self.z = np.asarray(z, float)

    def fitpoly(self, polydata):
        if polydata is None or len(polydata) < 3:
            return None
        poly = boundary_one_region(polydata)
        return None if poly is None or poly.is_empty else poly

    def footprint(self, polygon, y):
        if polygon is None or polygon.is_empty:
            return {"polygon": None, "area": 0.0, "elements": 0, "good": 0, "density": 0.0, "purity": 0.0}
        elements = int(np.sum(pointwise_covers(polygon, self.z)))
        good = int(np.sum(pointwise_covers(polygon, self.z[y])))
        area = float(polygon.area)
        return {"polygon": polygon, "area": area, "elements": elements, "good": good,
                "density": elements / area if area else 0.0,
                "purity": good / elements if elements else 0.0}

    def build(self, y):
        ig = np.unique(self.z[y], axis=0)
        if len(ig) < 3:
            return self.footprint(None, y)
        nn = int(max(min(np.ceil(np.sum(y) / 20), 100), 3))
        labels = TraceStage.dbscan(ig, nn, TraceStage.epsilon(ig, nn))
        polys = [self.fitpoly(ig[labels == i]) for i in range(1, int(labels.max()) + 1)]
        polys = [p for p in polys if p is not None]
        return self.footprint(unary_union(polys) if polys else None, y)

    def tight(self, polygon, y):
        parts = polygon.geoms if isinstance(polygon, MultiPolygon) else [polygon]
        kept = []
        for part in parts:
            data = self.z[pointwise_covers(part, self.z) & y]
            aux = self.fitpoly(data) if len(data) >= 3 else None
            if aux is not None:
                kept.append(aux)
        return unary_union(kept) if kept else None

    def contra(self, base, test, yb, yt):
        if base["polygon"] is None or test["polygon"] is None:
            return base, test
        pb, pt = base["polygon"], test["polygon"]
        tries, maxtries = 1, 3
        contradiction = pb.intersection(pt)
        while not contradiction.is_empty and contradiction.area > 0:
            n = np.sum(pointwise_covers(contradiction, self.z))
            purity_b = np.sum(pointwise_covers(contradiction, self.z[yb])) / n if n else 0.0
            purity_t = np.sum(pointwise_covers(contradiction, self.z[yt])) / n if n else 0.0
            if purity_b > purity_t:
                pt = pt.difference(contradiction)
                if tries < maxtries and not pt.is_empty:
                    pt = self.tight(pt, yt)
            elif purity_t > purity_b:
                pb = pb.difference(contradiction)
                if tries < maxtries and not pb.is_empty:
                    pb = self.tight(pb, yb)
            else:
                pb, pt = pb.difference(contradiction), pt.difference(contradiction)
            if pb is None or pt is None or pb.is_empty or pt.is_empty:
                break
            contradiction = pb.intersection(pt)
            tries += 1
        return self.footprint(pb, yb), self.footprint(pt, yt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--zipdir", type=Path, default=ZIPDIR)
    parser.add_argument("--algos", nargs="*", default=None, help="good/bad footprints of these")
    args = parser.parse_args(argv)
    d = args.zipdir
    model = sio.loadmat(d / "model.mat", squeeze_me=True, struct_as_record=False)
    coords = pd.read_csv(d / "coordinates.csv", index_col=0)
    ybin = pd.read_csv(d / "algorithm_bin.csv", index_col=0).loc[coords.index].astype(bool)
    fp = pd.read_csv(d / "footprint_performance.csv", index_col=0)
    algos = list(ybin.columns)
    tr = Trace2020(coords.to_numpy(float))
    space = tr.build(np.ones(len(coords), bool))
    ms = model["trace"].space
    print(f"space: area {space['area']:.4f} (MATLAB {ms.area:.4f}), elements {space['elements']} "
          f"(MATLAB {ms.elements})")
    for a in args.algos or algos:
        i = algos.index(a)
        y = ybin[a].to_numpy(bool)
        good, bad = tr.build(y), tr.build(~y)
        g2, b2 = tr.contra(good, bad, y, ~y)
        mg = model["trace"].good[i]
        print(f"{a}: good before contra area {good['area']:.4f} ({good['elements']} inside, purity "
              f"{good['purity']:.3f}); bad {bad['area']:.4f}")
        print(f"   after good-vs-bad contra: area {g2['area']:.4f} norm {g2['area'] / space['area']:.3f} "
              f"elements {g2['elements']} purity {g2['purity']:.3f} | MATLAB area {float(mg.area):.4f} "
              f"norm {fp.loc[a, 'Area_Good_Normalized']} elements {mg.elements} purity {float(mg.purity):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
