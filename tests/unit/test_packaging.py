"""What an installed wheel needs has to be inside the packages it ships."""

import ast
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

import apgi_framework.platform_utils as platform_utils
from apgi_framework.utils.dependency_checker import CORE_DEPENDENCIES, SECURITY_DEPENDENCIES

ROOT = Path(__file__).resolve().parents[2]
SHIPPED = ("api", "apgi_framework", "apgi_gui")


@pytest.mark.parametrize("name", ["default.yaml", "model_registry.yaml"])
def test_packaged_config_matches_the_repository_copy(name):
    """If this fails, copy config/<name> to apgi_framework/config/<name>."""
    packaged = ROOT / "apgi_framework" / "config" / name
    assert packaged.read_bytes() == (ROOT / "config" / name).read_bytes()


def test_config_is_found_without_a_project_root(tmp_path, monkeypatch):
    package = tmp_path / "apgi_framework"
    (package / "config").mkdir(parents=True)
    (package / "config" / "default.yaml").write_text("a: 1\n")
    monkeypatch.setattr(platform_utils, "__file__", str(package / "platform_utils.py"))
    found = platform_utils.get_resource_path("config/default.yaml")
    assert found == package / "config" / "default.yaml"


def test_shipped_code_does_not_import_unshipped_folders():
    unshipped = {
        path.name
        for path in ROOT.iterdir()
        if path.is_dir() and path.name.isidentifier() and path.name not in SHIPPED
    }
    found = []
    for package in SHIPPED:
        for path in (ROOT / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom) and not node.level:
                    names = [node.module or ""]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                found += [f"{path}: {n}" for n in names if n.split(".")[0] in unshipped]
    assert found == []


def test_start_up_check_requires_exactly_the_declared_dependencies():
    """The API refuses to start when a core dependency is missing."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    declared = {}
    for spec in project["dependencies"]:
        requirement = Requirement(spec)
        declared[requirement.name.lower()] = str(requirement.specifier)
    checked = {
        info.get("package_name", name).lower(): f">={info['min_version']}"
        for name, info in CORE_DEPENDENCIES.items()
    }
    assert checked == declared


def test_production_check_is_met_by_the_api_extra():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]
    api = {Requirement(spec).name.lower() for spec in extras["api"]}
    needed = {i.get("package_name", n).lower() for n, i in SECURITY_DEPENDENCIES.items()}
    assert needed <= api


def test_importing_the_version_module_keeps_the_version_string():
    code = (
        "import apgi_framework, importlib, api.services.health_check;"
        "importlib.import_module('apgi_framework.__version__');"
        "assert isinstance(apgi_framework.__version__, str)"
    )
    env = {**os.environ, "ENVIRONMENT": "development"}
    done = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True)
    assert done.returncode == 0, done.stderr[-500:]
