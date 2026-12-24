#!/usr/bin/env python3
"""
Backup and Restore System for APGI Framework
==========================================

Comprehensive backup and restore functionality for:
- Configuration files
- Cache data
- Log files
- User data and results
- Model checkpoints
- Experiment data
"""

import hashlib
import json
import os
import shutil
import tarfile
import threading
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Any, Dict, List, Optional, Union

# Add project root to Python path for direct execution
if __name__ == "__main__":
    import sys

    PROJECT_ROOT = Path(__file__).parent.parent
    sys.path.insert(0, str(PROJECT_ROOT))

# APGI imports with fallback
try:
    from apgi_framework.logging.standardized_logging import get_logger

    apgi_logger = get_logger(__name__)
except ImportError:
    import logging

    # Create a fallback logger
    class MockAPGILogger:
        def __init__(self):
            self.logger = logging.getLogger(__name__)

    _fallback_logger: Any = MockAPGILogger()
    apgi_logger = _fallback_logger


@dataclass
class BackupMetadata:
    """Metadata for backup files."""

    backup_id: str
    timestamp: str
    description: str
    version: str
    components: List[str]
    file_count: int
    total_size_mb: float
    checksum: str
    compressed: bool = True


class BackupManager:
    """Comprehensive backup and restore system for APGI framework."""

    def __init__(self, backup_dir: Union[str, Path] = "backups"):
        self.backup_dir = Path(backup_dir)
        self.backup_dir.mkdir(parents=True, exist_ok=True)

        # Project root directory
        self.project_root = Path(__file__).parent.parent

        # Default backup components
        self.backup_components = {
            "config": {
                "paths": ["config/", "utils/config/"],
                "description": "Configuration files",
            },
            "cache": {
                "paths": ["cache/", "utils/data/cache/"],
                "description": "Cache data",
            },
            "logs": {"paths": ["logs/", "utils/logs/"], "description": "Log files"},
            "results": {
                "paths": ["results/", "output/", "exports/"],
                "description": "Results and exports",
            },
            "models": {
                "paths": ["models/", "checkpoints/"],
                "description": "Model checkpoints",
            },
            "data": {"paths": ["data/", "datasets/"], "description": "Data files"},
        }

        # Thread lock for backup operations
        self._lock = threading.Lock()

        # Backup history
        self.history_file = self.backup_dir / "backup_history.json"
        self.backup_history = self._load_history()

    def _load_history(self) -> List[Dict[str, Any]]:
        """Load backup history from file."""
        if self.history_file.exists():
            try:
                with open(self.history_file, "r") as f:
                    history = json.load(f)
                    if isinstance(history, list) and all(
                        isinstance(item, dict) for item in history
                    ):
                        return history
                    else:
                        apgi_logger.logger.warning(
                            "Invalid backup history format, returning empty list"
                        )
                        return []
            except (json.JSONDecodeError, FileNotFoundError, PermissionError) as e:
                apgi_logger.logger.warning(f"Error loading backup history: {e}")
                return []
        return []

    def _save_history(self) -> None:
        """Save backup history to file."""
        try:
            with open(self.history_file, "w") as f:
                json.dump(self.backup_history, f, indent=2)
        except (PermissionError, IOError) as e:
            apgi_logger.logger.error(f"Error saving backup history: {e}")

    def _generate_backup_id(self) -> str:
        """Generate unique backup ID."""
        base = f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        backup_id, n = base, 1
        while any((self.backup_dir / f"{backup_id}{ext}").exists() for ext in (".zip", ".tar")):
            n += 1
            backup_id = f"{base}_{n}"
        return backup_id

    def _calculate_checksum(self, file_path: Path) -> str:
        """Calculate SHA-256 checksum of file."""
        hash_sha256 = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_sha256.update(chunk)
            return hash_sha256.hexdigest()
        except (FileNotFoundError, PermissionError) as e:
            apgi_logger.logger.warning(f"Error calculating checksum for {file_path}: {e}")
            return ""

    def _get_directory_size(self, path: Path) -> int:
        """Get total size of directory in bytes."""
        total_size = 0
        try:
            for dirpath, dirnames, filenames in os.walk(path):
                for filename in filenames:
                    filepath = Path(dirpath) / filename
                    if filepath.exists():
                        total_size += filepath.stat().st_size
        except (OSError, PermissionError) as e:
            apgi_logger.logger.warning(f"Error calculating size for {path}: {e}")
        return total_size

    def _collect_files(self, components: List[str]) -> List[Path]:
        """Collect all files to backup based on components."""
        files_to_backup = []

        for component in components:
            if component not in self.backup_components:
                apgi_logger.logger.warning(f"Unknown backup component: {component}")
                continue

            component_config = self.backup_components[component]

            for path_pattern in component_config["paths"]:
                path = self.project_root / path_pattern

                if path.exists():
                    if path.is_file():
                        files_to_backup.append(path)
                    elif path.is_dir():
                        for file_path in path.rglob("*"):
                            if file_path.is_file():
                                files_to_backup.append(file_path)
                else:
                    apgi_logger.logger.debug(f"Path does not exist: {path}")

        # Remove duplicates and sort
        files_to_backup = sorted(list(set(files_to_backup)))
        return files_to_backup

    def create_backup(
        self,
        components: Optional[List[str]] = None,
        description: str = "",
        compress: bool = True,
        include_metadata: bool = True,
    ) -> str:
        """
        Create a backup of specified components.

        Args:
            components: List of components to backup (default: all)
            description: Backup description
            compress: Whether to compress the backup
            include_metadata: Whether to include metadata file

        Returns:
            Backup ID
        """
        with self._lock:
            backup_id = self._generate_backup_id()

            # Default to all components if none specified
            if components is None:
                components = list(self.backup_components.keys())

            apgi_logger.logger.info(f"Creating backup {backup_id} with components: {components}")

            # Collect files to backup
            files_to_backup = self._collect_files(components)

            if not files_to_backup:
                apgi_logger.logger.warning("No files found to backup")
                return ""

            # Calculate total size
            total_size = sum(f.stat().st_size for f in files_to_backup if f.exists())
            total_size_mb = total_size / (1024 * 1024)

            # Create backup file
            if compress:
                backup_file = self.backup_dir / f"{backup_id}.zip"
                self._create_zip_backup(backup_file, files_to_backup, backup_id, include_metadata)
            else:
                backup_file = self.backup_dir / f"{backup_id}.tar"
                self._create_tar_backup(backup_file, files_to_backup, backup_id, include_metadata)

            # Calculate checksum
            checksum = self._calculate_checksum(backup_file)

            # Create metadata
            metadata = BackupMetadata(
                backup_id=backup_id,
                timestamp=datetime.now().isoformat(),
                description=description,
                version="1.0",
                components=components,
                file_count=len(files_to_backup),
                total_size_mb=total_size_mb,
                checksum=checksum,
                compressed=compress,
            )

            # Save metadata
            metadata_file = self.backup_dir / f"{backup_id}_metadata.json"
            with open(metadata_file, "w") as f:
                json.dump(asdict(metadata), f, indent=2)

            # Update history
            self.backup_history.append(asdict(metadata))
            self._save_history()

            apgi_logger.logger.info(
                f"Backup created successfully: {backup_file} "
                f"({total_size_mb:.2f} MB, {len(files_to_backup)} files)"
            )

            return backup_id

    def _create_zip_backup(
        self,
        backup_file: Path,
        files_to_backup: List[Path],
        backup_id: str,
        include_metadata: bool,
    ) -> None:
        """Create compressed ZIP backup."""
        with zipfile.ZipFile(backup_file, "w", zipfile.ZIP_DEFLATED) as zipf:
            for file_path in files_to_backup:
                try:
                    # Calculate relative path from project root
                    relative_path = file_path.relative_to(self.project_root)
                    zipf.write(file_path, relative_path)
                except (ValueError, OSError) as e:
                    apgi_logger.logger.warning(f"Error adding {file_path} to backup: {e}")

            # Add backup metadata
            if include_metadata:
                backup_info = {
                    "backup_id": backup_id,
                    "created_at": datetime.now().isoformat(),
                    "created_by": "APGI Backup Manager",
                    "file_list": [str(f.relative_to(self.project_root)) for f in files_to_backup],
                }
                zipf.writestr("backup_info.json", json.dumps(backup_info, indent=2))

    def _create_tar_backup(
        self,
        backup_file: Path,
        files_to_backup: List[Path],
        backup_id: str,
        include_metadata: bool,
    ) -> None:
        """Create uncompressed TAR backup."""
        with tarfile.open(backup_file, "w") as tarf:
            for file_path in files_to_backup:
                try:
                    relative_path = file_path.relative_to(self.project_root)
                    tarf.add(file_path, relative_path)
                except (ValueError, OSError) as e:
                    apgi_logger.logger.warning(f"Error adding {file_path} to backup: {e}")

            # Add backup metadata
            if include_metadata:
                backup_info = {
                    "backup_id": backup_id,
                    "created_at": datetime.now().isoformat(),
                    "created_by": "APGI Backup Manager",
                    "file_list": [str(f.relative_to(self.project_root)) for f in files_to_backup],
                }

                # Create temporary metadata file
                import tempfile

                with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
                    json.dump(backup_info, tmp, indent=2)
                    tmp_path = Path(tmp.name)

                tarf.add(tmp_path, "backup_info.json")
                tmp_path.unlink()  # Clean up temporary file

    def list_backups(self) -> List[Dict[str, Any]]:
        """List all available backups."""
        backups = []

        for metadata_file in self.backup_dir.glob("*_metadata.json"):
            backup_id = metadata_file.name[: -len("_metadata.json")]

            if any((self.backup_dir / f"{backup_id}{ext}").exists() for ext in (".zip", ".tar")):
                try:
                    with open(metadata_file, "r") as f:
                        metadata = json.load(f)
                    backups.append(metadata)
                except (json.JSONDecodeError, FileNotFoundError) as e:
                    apgi_logger.logger.warning(f"Error reading metadata for {backup_id}: {e}")

        # Sort by timestamp (newest first)
        backups.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        return backups

    def restore_backup(
        self,
        backup_id: str,
        target_dir: Optional[Path] = None,
        components: Optional[List[str]] = None,
        overwrite: bool = False,
    ) -> bool:
        """
        Restore from backup.

        Args:
            backup_id: ID of backup to restore
            target_dir: Target directory for restore (default: project root)
            components: Specific components to restore (default: all)
            overwrite: Whether to overwrite existing files

        Returns:
            True if restore successful
        """
        with self._lock:
            # Find backup file
            backup_file = None
            for ext in [".zip", ".tar"]:
                potential_file = self.backup_dir / f"{backup_id}{ext}"
                if potential_file.exists():
                    backup_file = potential_file
                    break

            if not backup_file:
                apgi_logger.logger.error(f"Backup file not found: {backup_id}")
                return False

            # Set target directory
            if target_dir is None:
                target_dir = self.project_root

            target_dir = Path(target_dir)
            target_dir.mkdir(parents=True, exist_ok=True)

            apgi_logger.logger.info(f"Restoring backup {backup_id} to {target_dir}")

            try:
                if backup_file.suffix == ".zip":
                    success = self._restore_zip_backup(
                        backup_file, target_dir, components, overwrite
                    )
                else:
                    success = self._restore_tar_backup(
                        backup_file, target_dir, components, overwrite
                    )

                if success:
                    apgi_logger.logger.info(f"Backup {backup_id} restored successfully")
                else:
                    apgi_logger.logger.error(f"Failed to restore backup {backup_id}")

                return success

            except Exception as e:
                apgi_logger.logger.error(f"Error restoring backup {backup_id}: {e}")
                return False

    def _restore_member(
        self, name: str, source: Optional[IO[bytes]], target_dir: Path, overwrite: bool
    ) -> bool:
        """Write one archived file. Existing files stay untouched unless ``overwrite``."""
        root = target_dir.resolve()
        target_path = (root / name).resolve()
        if not target_path.is_relative_to(root):
            apgi_logger.logger.error(f"Refusing path outside the restore directory: {name}")
            return False
        if source is None:
            apgi_logger.logger.error(f"Not a regular file in the backup: {name}")
            return False
        if target_path.exists() and not overwrite:
            apgi_logger.logger.warning(f"Skipping existing file: {target_path}")
            return True
        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with open(target_path, "wb") as target:
                shutil.copyfileobj(source, target)
        except OSError as e:
            apgi_logger.logger.error(f"Error extracting {name}: {e}")
            return False
        return True

    def _select(self, names: List[str], components: Optional[List[str]]) -> List[str]:
        names = [n for n in names if n != "backup_info.json"]
        return self._filter_files_by_components(names, components) if components else names

    def _restore_zip_backup(
        self,
        backup_file: Path,
        target_dir: Path,
        components: Optional[List[str]],
        overwrite: bool,
    ) -> bool:
        """Restore from ZIP backup."""
        with zipfile.ZipFile(backup_file, "r") as zipf:
            for name in self._select(zipf.namelist(), components):
                with zipf.open(name) as source:
                    if not self._restore_member(name, source, target_dir, overwrite):
                        return False
        return True

    def _restore_tar_backup(
        self,
        backup_file: Path,
        target_dir: Path,
        components: Optional[List[str]],
        overwrite: bool,
    ) -> bool:
        """Restore from TAR backup."""
        with tarfile.open(backup_file, "r") as tarf:
            for name in self._select(tarf.getnames(), components):
                source = tarf.extractfile(name)
                if not self._restore_member(name, source, target_dir, overwrite):
                    return False
        return True

    def _filter_files_by_components(self, file_list: List[str], components: List[str]) -> List[str]:
        """Filter file list by specified components."""
        filtered_files = []

        for component in components:
            if component not in self.backup_components:
                continue

            component_config = self.backup_components[component]

            for path_pattern in component_config["paths"]:
                # Add files matching component paths
                for file_path in file_list:
                    if file_path.startswith(path_pattern):
                        filtered_files.append(file_path)

        return list(set(filtered_files))  # Remove duplicates

    def delete_backup(self, backup_id: str) -> bool:
        """Delete a backup."""
        backup_exists = False

        # Check if backup exists
        for ext in [".zip", ".tar"]:
            backup_file = self.backup_dir / f"{backup_id}{ext}"
            if backup_file.exists():
                backup_exists = True
                break

        metadata_file = self.backup_dir / f"{backup_id}_metadata.json"
        if metadata_file.exists():
            backup_exists = True

        if not backup_exists:
            apgi_logger.logger.warning(f"Backup not found: {backup_id}")
            return False

        success = True

        # Delete backup file
        for ext in [".zip", ".tar"]:
            backup_file = self.backup_dir / f"{backup_id}{ext}"
            if backup_file.exists():
                try:
                    backup_file.unlink()
                    apgi_logger.logger.info(f"Deleted backup file: {backup_file}")
                except OSError as e:
                    apgi_logger.logger.error(f"Error deleting backup file {backup_file}: {e}")
                    success = False

        # Delete metadata file
        if metadata_file.exists():
            try:
                metadata_file.unlink()
                apgi_logger.logger.info(f"Deleted metadata file: {metadata_file}")
            except OSError as e:
                apgi_logger.logger.error(f"Error deleting metadata file {metadata_file}: {e}")
                success = False

        # Update history
        if success:
            self.backup_history = [
                b for b in self.backup_history if b.get("backup_id") != backup_id
            ]
            self._save_history()

        return success

    def cleanup_old_backups(self, keep_count: int = 10) -> int:
        """Clean up old backups, keeping only the most recent ones."""
        backups = self.list_backups()

        if len(backups) <= keep_count:
            return 0

        # Sort by timestamp and keep the most recent
        backups_to_delete = backups[keep_count:]
        deleted_count = 0

        for backup in backups_to_delete:
            backup_id = backup.get("backup_id")
            if backup_id and self.delete_backup(backup_id):
                deleted_count += 1

        apgi_logger.logger.info(f"Cleaned up {deleted_count} old backups")
        return deleted_count

    def verify_backup(self, backup_id: str) -> bool:
        """Verify backup integrity."""
        # Find backup file
        backup_file = None
        for ext in [".zip", ".tar"]:
            potential_file = self.backup_dir / f"{backup_id}{ext}"
            if potential_file.exists():
                backup_file = potential_file
                break

        if not backup_file:
            return False

        # Load metadata
        metadata_file = self.backup_dir / f"{backup_id}_metadata.json"
        if not metadata_file.exists():
            return False

        try:
            with open(metadata_file, "r") as f:
                metadata = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return False

        # Verify checksum
        expected_checksum = metadata.get("checksum")
        if expected_checksum:
            actual_checksum = self._calculate_checksum(backup_file)
            if actual_checksum != expected_checksum:
                apgi_logger.logger.error(f"Backup checksum mismatch for {backup_id}")
                return False

        # Test file integrity
        try:
            if backup_file.suffix == ".zip":
                with zipfile.ZipFile(backup_file, "r") as zipf:
                    if zipf.testzip() is not None:
                        return False
            else:
                with tarfile.open(backup_file, "r") as tarf:
                    tarf.getmembers()
        except (zipfile.BadZipFile, tarfile.ReadError) as e:
            apgi_logger.logger.error(f"Backup file corruption detected for {backup_id}: {e}")
            return False

        return True


# Global backup manager instance
backup_manager = BackupManager()


# CLI commands for backup management
def create_backup_cli(components: str = "", description: str = "") -> str:
    """CLI command to create backup."""
    component_list = components.split(",") if components else None
    return backup_manager.create_backup(component_list, description)


def list_backups_cli() -> List[Dict[str, Any]]:
    """CLI command to list backups."""
    return backup_manager.list_backups()


def restore_backup_cli(backup_id: str, target_dir: str = "") -> bool:
    """CLI command to restore backup."""
    target = Path(target_dir) if target_dir else None
    return backup_manager.restore_backup(backup_id, target)


def delete_backup_cli(backup_id: str) -> bool:
    """CLI command to delete backup."""
    return backup_manager.delete_backup(backup_id)


def cleanup_backups_cli(keep_count: int = 10) -> int:
    """CLI command to cleanup old backups."""
    return backup_manager.cleanup_old_backups(keep_count)


if __name__ == "__main__":
    # Test backup system
    print("Testing APGI Backup Manager")

    # Create a test backup
    backup_id = backup_manager.create_backup(
        components=["config", "logs"], description="Test backup"
    )
    print(f"Created backup: {backup_id}")

    # List backups
    backups = backup_manager.list_backups()
    print(f"Available backups: {len(backups)}")

    # Verify backup
    if backup_id:
        is_valid = backup_manager.verify_backup(backup_id)
        print(f"Backup verification: {'PASS' if is_valid else 'FAIL'}")
