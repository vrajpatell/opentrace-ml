"""Datasets: manifests, checksums, privacy, the packaged demo and the catalogue."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from opentrace_ml import fieldkit
from opentrace_ml.fieldkit import (
    DatasetError,
    Source,
    list_datasets,
    load_dataset,
    open_dataset,
    save_dataset,
)
from opentrace_ml.fieldkit.catalog import CATALOG, entry
from opentrace_ml.fieldkit.dataset import _layers, find_dataset
from opentrace_ml.fieldkit.manifest import DatasetManifest, read_manifest

SOURCE = Source("Test", "1", "CC0-1.0", "https://example.org", "Test people", "",
                "2027-01-01T00:00:00Z", "")
FIELDS = {
    "dataset_id": "x", "version": "1", "created_at": "2027-01-01T00:00:00Z",
    "visibility": "public", "evidence": "synthetic", "box": (73.0, 22.0, 73.1, 22.1),
    "sources": (SOURCE,), "files": {},
}


def test_round_trip_is_exact_and_repeatable(tmp_path):
    town = load_dataset("synthetic_town")
    first = save_dataset(town, tmp_path / "a")
    second = save_dataset(town, tmp_path / "b")
    assert first.manifest == second.manifest
    again = open_dataset(tmp_path / "a")
    assert again.network.to_dict() == town.network.to_dict()
    assert _layers(again) == _layers(town)
    assert [b.building_id for b in again.buildings] == [b.building_id for b in town.buildings]


@pytest.mark.parametrize("name", ["network.json.gz", "buildings.npz", "layers.json.gz"])
def test_changed_or_missing_files_are_refused(tmp_path, name):
    save_dataset(load_dataset("synthetic_town"), tmp_path)
    data = bytearray((tmp_path / name).read_bytes())
    data[len(data) // 2] ^= 1
    (tmp_path / name).write_bytes(bytes(data))
    with pytest.raises(DatasetError, match="checksum"):
        open_dataset(tmp_path)
    (tmp_path / name).unlink()
    with pytest.raises(DatasetError, match="missing"):
        open_dataset(tmp_path)


def test_old_layer_formats_fail_clearly(tmp_path):
    from opentrace_ml.fieldkit.dataset import _pack, _unpack
    from opentrace_ml.fieldkit.manifest import describe_file

    saved = save_dataset(load_dataset("synthetic_town"), tmp_path)
    path = tmp_path / "layers.json.gz"
    layers = _unpack(path)
    del layers["gates"][0]["stopping"]
    path.write_bytes(_pack(layers))
    files = {**saved.manifest.files, path.name: describe_file(path, 1)}
    (tmp_path / "manifest.json").write_text(replace(saved.manifest, files=files).to_json())
    with pytest.raises(DatasetError, match="prepare the dataset again"):
        open_dataset(tmp_path)


@pytest.mark.parametrize(
    "change",
    [{"visibility": "secret"}, {"evidence": "guess"}, {"sources": ()}, {"evidence": "field"},
     {"visibility": "private"}, {"box": (74.0, 22.0, 73.0, 22.1)}, {"dataset_id": "../x"},
     {"created_at": "2027-01-01"}],
)
def test_manifest_rules(change):
    with pytest.raises(ValueError):
        DatasetManifest(**{**FIELDS, **change})


def test_file_names_cannot_leave_the_folder():
    from opentrace_ml.fieldkit.manifest import FileEntry

    entry_ = FileEntry("0" * 64, 1, 1)
    for name in ("../a", "/etc/passwd", "a/b", "manifest.json"):
        with pytest.raises(DatasetError):
            DatasetManifest(**{**FIELDS, "files": {name: entry_}})
    with pytest.raises(DatasetError):
        DatasetManifest.from_json('{"contract": "fieldkit-dataset/v1"}')


def test_private_datasets_expire_and_stay_out_of_run_case(tmp_path, monkeypatch):
    town = load_dataset("synthetic_town")
    manifest = replace(
        town.manifest, dataset_id="trips", visibility="private", evidence="field",
        consent_purposes=("field_evaluation",), delete_by="2027-03-01T00:00:00Z",
    )
    save_dataset(replace(town, manifest=manifest), tmp_path / "trips")
    kept = read_manifest(tmp_path / "trips")
    assert not kept.expired(datetime(2027, 2, 1, tzinfo=timezone.utc))
    assert kept.expired(datetime(2027, 3, 1, tzinfo=timezone.utc))
    monkeypatch.setenv("OPENTRACE_FIELDKIT_DATA", str(tmp_path))
    with pytest.raises(DatasetError, match="Private"):
        load_dataset("trips")


def test_folder_and_manifest_must_agree(tmp_path, monkeypatch):
    save_dataset(load_dataset("synthetic_town"), tmp_path / "other_town")
    monkeypatch.setenv("OPENTRACE_FIELDKIT_DATA", str(tmp_path))
    with pytest.raises(DatasetError, match="disagree"):
        load_dataset("other_town")


def test_packaged_demo_is_intact_small_and_attributed():
    folder = find_dataset("vadodara_demo")
    assert folder is not None and {"synthetic_town", "vadodara_demo"} <= set(list_datasets())
    demo = open_dataset(folder)
    assert sum(p.stat().st_size for p in folder.iterdir()) < 600_000
    assert demo.manifest.evidence == "real_map"
    assert "OpenStreetMap contributors" in demo.manifest.attribution
    assert {"ODbL-1.0"} <= {s.licence for s in demo.manifest.sources}
    notice = (folder / "NOTICE.md").read_text(encoding="utf-8")
    assert "ODbL" in notice and "OpenStreetMap" in notice
    assert not demo.network.turn_data_complete
    assert any(r.level == 1 for r in demo.network.rules.values())
    assert any(r.divided for r in demo.network.rules.values())


def test_demo_with_a_changed_copy_is_refused(tmp_path):
    folder = find_dataset("vadodara_demo")
    shutil.copytree(folder, tmp_path / "vadodara_demo")
    document = json.loads((tmp_path / "vadodara_demo/manifest.json").read_text())
    document["files"]["buildings.npz"]["records"] = "many"
    document["unexpected"] = 1
    (tmp_path / "vadodara_demo/manifest.json").write_text(json.dumps(document))
    with pytest.raises(DatasetError):
        open_dataset(tmp_path / "vadodara_demo")


def test_catalogue_states_what_each_dataset_lacks():
    assert len({e.key for e in CATALOG}) == len(CATALOG)
    for item in CATALOG:
        assert item.licence and item.url.startswith("https://")
    assert entry("lade").commercial_use is not True


def test_importing_the_package_stays_light():
    code = (
        "import sys, opentrace_ml; assert not any('fieldkit' in m for m in sys.modules);"
        "import opentrace_ml.fieldkit;"
        "assert not {'osmium','xgboost','lightgbm','shapely'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    assert set(fieldkit.__all__) <= set(dir(fieldkit))
