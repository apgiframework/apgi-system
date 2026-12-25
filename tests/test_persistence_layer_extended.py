"""PersistenceLayer: storage, deletion, listing, and backups on every local backend."""

import numpy as np
import pandas as pd
import pytest

from apgi_framework.data.data_models import ExperimentalDataset, ExperimentMetadata
from apgi_framework.data.persistence_layer import PersistenceError, PersistenceLayer


@pytest.fixture(params=["hdf5", "sqlite", "hybrid"])
def layer(request, tmp_path):
    return PersistenceLayer(tmp_path, backend=request.param)


def dataset(experiment_id, value=1.0):
    return ExperimentalDataset(
        metadata=ExperimentMetadata(experiment_id=experiment_id, experiment_name=experiment_id),
        data={"trace": np.full(4, value)},
    )


def test_init_creates_directories(layer, tmp_path):
    assert all((tmp_path / name).is_dir() for name in ("metadata", "data", "backups"))
    assert layer.list_experiments() == []


def test_unknown_backend_is_refused(tmp_path):
    with pytest.raises(PersistenceError, match="Unknown backend"):
        PersistenceLayer(tmp_path, backend="invalid")


@pytest.mark.parametrize("bad", ["../path_traversal", "id with spaces", "id;with&special", ""])
def test_unsafe_experiment_ids_are_refused(layer, bad):
    for call in (
        layer._validate_experiment_id,
        layer.delete_experiment,
        layer.delete_experiment_with_backups,
        layer.create_backup,
    ):
        with pytest.raises(PersistenceError, match="Invalid experiment_id"):
            call(bad)


def test_numpy_round_trip(layer):
    layer.store_numpy_array("exp", "trace", np.arange(5.0))
    np.testing.assert_array_equal(layer.retrieve_numpy_array("exp", "trace"), np.arange(5.0))
    assert layer.retrieve_numpy_array("exp", "other") is None
    assert layer.retrieve_numpy_array("missing", "trace") is None


def test_dataframe_round_trip_keeps_text(layer):
    frame = pd.DataFrame({"n": [1, 2, 3], "label": ["a", "b", "ü"]})
    layer.store_data("exp", frame)
    pd.testing.assert_frame_equal(layer.retrieve_data("exp"), frame, check_dtype=False)


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}),
        pd.DataFrame({"a": [1.0, 2.0], "label": ["x", "y"]}),
    ],
)
def test_dataframe_inside_a_dataset(layer, frame):
    stored = dataset("exp")
    stored.data["frame"] = frame
    layer.store_dataset(stored)
    loaded = layer.load_dataset("exp").data["frame"]
    assert list(loaded.columns) == list(frame.columns)
    assert loaded.values.tolist() == frame.values.tolist()


def test_metadata_round_trip(layer):
    layer.save_metadata("exp", {"experiment_name": "pilot", "n_trials": 12})
    loaded = layer.get_metadata("exp")
    assert (loaded.experiment_name, loaded.n_trials) == ("pilot", 12)
    assert layer.list_experiments() == ["exp"]


def test_delete_removes_every_trace(layer):
    layer.store_dataset(dataset("gone"))
    layer.store_dataset(dataset("kept"))
    layer.store_numpy_array("gone", "extra", np.zeros(2))
    layer.delete_experiment("gone")

    assert layer.list_experiments() == ["kept"]
    with pytest.raises(PersistenceError):
        layer.load_dataset("gone")
    assert layer.retrieve_numpy_array("gone", "extra") is None
    # Storing only the metadata again must not bring the old arrays back
    layer.save_metadata("gone", {})
    assert layer.load_dataset("gone").data == {}
    np.testing.assert_array_equal(layer.load_dataset("kept").data["trace"], np.ones(4))


def test_restore_brings_back_a_deleted_experiment(layer):
    layer.store_dataset(dataset("exp", 7.0))
    layer.store_numpy_array("exp", "extra", np.arange(3))
    backup = layer.create_backup("exp")
    layer.delete_experiment("exp")

    assert layer.restore_backup(backup.backup_id) == "exp"
    np.testing.assert_array_equal(layer.load_dataset("exp").data["trace"], np.full(4, 7.0))
    np.testing.assert_array_equal(layer.retrieve_numpy_array("exp", "extra"), np.arange(3))
    assert len(layer.list_versions("exp")) == 1


def test_restore_leaves_other_experiments_alone(layer):
    layer.store_dataset(dataset("old", 1.0))
    layer.store_dataset(dataset("changed", 1.0))
    backup = layer.create_backup("old")
    layer.store_dataset(dataset("old", 2.0))
    layer.store_dataset(dataset("changed", 5.0))
    layer.store_dataset(dataset("newer", 9.0))

    layer.restore_backup(backup.backup_id)

    values = {name: layer.load_dataset(name).data["trace"][0] for name in layer.list_experiments()}
    assert values == {"old": 1.0, "changed": 5.0, "newer": 9.0}
    # and the backup itself can still be found
    assert [b.backup_id for b in layer.list_backups("old")] == [backup.backup_id]


def test_backups_made_together_stay_apart(layer):
    layer.store_dataset(dataset("exp", 1.0))
    first = layer.create_backup("exp")
    layer.store_dataset(dataset("exp", 2.0))
    second = layer.create_backup("exp")

    assert first.backup_path != second.backup_path
    layer.restore_backup(first.backup_id)
    assert layer.load_dataset("exp").data["trace"][0] == 1.0


def test_restore_unknown_backup(layer):
    with pytest.raises(PersistenceError, match="not found"):
        layer.restore_backup("nope")
