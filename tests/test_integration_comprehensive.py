"""End-to-end runs of the real components, with nothing patched out."""

import numpy as np
import pytest

from apgi_framework.config import ConfigManager
from apgi_framework.data.data_models import ExperimentalDataset, ExperimentMetadata
from apgi_framework.data.storage_manager import StorageManager
from apgi_framework.exceptions import APGIFrameworkError
from apgi_framework.main_controller import MainApplicationController


@pytest.fixture
def controller(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    controller = MainApplicationController()
    controller.initialize_system()
    yield controller
    controller.shutdown_system()


def test_components_need_initialisation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    controller = MainApplicationController()
    for call in (controller.get_mathematical_engine, controller.run_system_validation):
        with pytest.raises(APGIFrameworkError):
            call()


def test_system_validation_passes(controller):
    result = controller.run_system_validation()
    assert result["overall"] is True, result


def test_falsification_workflow_reports_a_result(controller):
    result = controller.execute_falsification_workflow({"n_participants": 6, "n_trials": 20})
    assert result["success"] is True, result
    assert "test_result" in result


def test_failure_is_reported_as_failure(controller):
    result = controller.execute_analysis_pipeline(None)
    assert result["success"] is False
    assert result["error"]


@pytest.mark.parametrize("backend", ["hdf5", "sqlite", "hybrid"])
def test_store_back_up_delete_and_restore(tmp_path, backend):
    store = StorageManager(tmp_path, backend=backend, auto_validate=False, auto_backup=False)
    data = {"signal": np.random.default_rng(0).normal(size=100_000)}
    metadata = ExperimentMetadata(experiment_id="exp", experiment_name="pilot")
    store.store_dataset(ExperimentalDataset(metadata=metadata, data=data))
    backup = store.create_backup("exp")
    store.delete_dataset("exp", confirm=True)
    store.persistence.restore_backup(backup.backup_id)

    np.testing.assert_array_equal(
        store.persistence.load_dataset("exp").data["signal"], data["signal"]
    )


def test_config_reaches_the_controller(controller):
    assert isinstance(controller.config_manager, ConfigManager)
    assert controller.is_initialized
