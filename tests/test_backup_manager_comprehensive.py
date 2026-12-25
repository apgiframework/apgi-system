"""Backups on disk: creation, integrity, restore safety and retention."""

import io
import json
import tarfile
import zipfile

import pytest

from utils.backup_manager import BackupManager


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    for name, text in {
        "config/a.json": "{}",
        "data/run.csv": "1,2",
        "data/sub/deep.txt": "deep",
        "notes.txt": "not a component",
    }.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


@pytest.fixture
def manager(tmp_path, project):
    manager = BackupManager(tmp_path / "nested" / "backups")
    manager.project_root = project
    return manager


@pytest.fixture(params=[True, False], ids=["zip", "tar"])
def compress(request):
    return request.param


def test_metadata_describes_the_archive(manager, compress):
    backup_id = manager.create_backup(["config", "data"], "first", compress=compress)
    (entry,) = manager.list_backups()
    assert entry["backup_id"] == backup_id
    assert entry["description"] == "first"
    assert entry["file_count"] == 3
    assert entry["compressed"] is compress
    assert len(entry["checksum"]) == 64
    assert manager.verify_backup(backup_id)


def test_ids_are_unique_within_one_second(manager):
    ids = [manager.create_backup(["config"]) for _ in range(5)]
    assert len(set(ids)) == 5
    assert len(manager.list_backups()) == 5


def test_nothing_to_back_up(manager):
    assert manager.create_backup(["models"]) == ""
    assert manager.create_backup(["no-such-component"]) == ""
    assert manager.list_backups() == []


def test_round_trip(manager, tmp_path, compress):
    backup_id = manager.create_backup(["config", "data"], compress=compress)
    target = tmp_path / "restored"
    assert manager.restore_backup(backup_id, target)
    restored = {str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()}
    assert restored == {"config/a.json", "data/run.csv", "data/sub/deep.txt"}


def test_restore_one_component(manager, tmp_path, compress):
    backup_id = manager.create_backup(["config", "data"], compress=compress)
    target = tmp_path / "restored"
    assert manager.restore_backup(backup_id, target, components=["config"])
    assert (target / "config/a.json").exists() and not (target / "data").exists()


@pytest.mark.parametrize("overwrite,expected", [(False, "edited"), (True, "1,2")])
def test_existing_files(manager, project, compress, overwrite, expected):
    backup_id = manager.create_backup(["data"], compress=compress)
    (project / "data/run.csv").write_text("edited")
    assert manager.restore_backup(backup_id, overwrite=overwrite)
    assert (project / "data/run.csv").read_text() == expected


def test_restore_never_leaves_the_target_directory(manager, tmp_path, compress):
    if compress:
        with zipfile.ZipFile(manager.backup_dir / "evil.zip", "w") as archive:
            archive.writestr("../escaped.txt", "x")
    else:
        with tarfile.open(manager.backup_dir / "evil.tar", "w") as archive:
            info = tarfile.TarInfo("../escaped.txt")
            info.size = 1
            archive.addfile(info, io.BytesIO(b"x"))
    assert not manager.restore_backup("evil", tmp_path / "restored")
    assert not (tmp_path / "escaped.txt").exists()


def test_corruption_is_detected(manager, compress):
    backup_id = manager.create_backup(["data"], compress=compress)
    archive = next(manager.backup_dir.glob(f"{backup_id}.*"))
    archive.write_bytes(archive.read_bytes()[:-20] + b"corrupted")
    assert not manager.verify_backup(backup_id)


def test_unknown_backup(manager, tmp_path):
    assert not manager.verify_backup("missing")
    assert not manager.restore_backup("missing", tmp_path)
    assert not manager.delete_backup("missing")


def test_cleanup_keeps_the_newest_of_both_formats(manager):
    ids = [manager.create_backup(["config"], compress=i % 2 == 0) for i in range(4)]
    assert manager.cleanup_old_backups(keep_count=2) == 2
    assert {b["backup_id"] for b in manager.list_backups()} == set(ids[2:])
    assert [b["backup_id"] for b in manager.backup_history] == ids[2:]


def test_history_survives_a_restart(manager, tmp_path):
    backup_id = manager.create_backup(["config"])
    again = BackupManager(manager.backup_dir)
    assert [b["backup_id"] for b in again.backup_history] == [backup_id]


@pytest.mark.parametrize("content", ["not json", json.dumps({"a": 1}), json.dumps([1])])
def test_damaged_history_is_ignored(manager, content):
    manager.history_file.write_text(content)
    assert BackupManager(manager.backup_dir).backup_history == []
