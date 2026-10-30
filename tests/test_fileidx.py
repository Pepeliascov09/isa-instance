"""A subset of the instances through selvars.fileidx (index file of metadata rows).

instancespace 0.3.0's PRELIM returns the subset's labels as
PrelimOutput.instlabels, but Model.data.inst_labels keeps every row of the
metadata, so Model.save_to_csv fails ("Shape of passed values is (100, 2),
indices imply (150, 2)"). The engine filters the labels before writing and
records it in run_info.json["instance_subset"].

Runs the engine on iris with 100 of its 150 rows, in the default and in the
upstream-compat mode (a few seconds each). Needs the .venv-isa.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

engine = pytest.importorskip("isaspace.engine")

METADATA = ROOT / "resultados" / "isa" / "iris" / "metadata.csv"
ROWS = [i for i in range(1, 151) if i % 3]          # one-based, 100 rows


@pytest.fixture(scope="module", params=[False, True], ids=["default", "upstream_compat"])
def run(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("fileidx")
    index_file = folder / "indexes.csv"
    index_file.write_text("\n".join(map(str, ROWS)) + "\n")
    out = folder / "out"
    options = {"selvars": {"fileidxflag": True, "fileidx": str(index_file)}}
    engine.run_instancespace(METADATA, out, options=options, upstream_compat=request.param)
    return out


def _metadata():
    meta = pd.read_csv(METADATA, dtype={"instances": str}).set_index("instances")
    return meta, list(meta.index[[r - 1 for r in ROWS]])


def test_outputs_have_the_rows_of_the_index_file(run):
    meta, expected = _metadata()
    coords = pd.read_csv(run / "coordinates.csv", dtype={"Row": str})
    assert list(coords["Row"]) == expected
    raw = pd.read_csv(run / "feature_raw.csv", dtype={"Row": str}).set_index("Row")
    np.testing.assert_allclose(raw.to_numpy(float),
                               meta.loc[expected, [f"feature_{c}" for c in raw.columns]].to_numpy(float))
    algos = pd.read_csv(run / "algorithm_raw.csv", dtype={"Row": str}).set_index("Row")
    np.testing.assert_allclose(algos.to_numpy(float),
                               meta.loc[expected, [f"algo_{c}" for c in algos.columns]].to_numpy(float))
    for name in ("algorithm_bin.csv", "portfolio.csv", "portfolio_svm.csv", "pythia_proba.csv",
                 "pythia_selection.csv"):
        rows = pd.read_csv(run / name, dtype={"Row": str})["Row"]
        assert list(rows) == expected, name


def test_run_info_records_the_filter(run):
    info = json.loads((run / "run_info.json").read_text())
    assert info["n_instances_input"] == 150 and info["n_instances"] == len(ROWS)
    rec = info["instance_subset"]
    assert rec["selection"] == "fileidx"
    assert rec["labels_filtered"] is True
    assert (rec["n_labels_before"], rec["n_instances"]) == (150, len(ROWS))
