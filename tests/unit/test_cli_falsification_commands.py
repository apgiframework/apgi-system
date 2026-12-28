"""The falsification commands of the CLI, run against the real controller."""

import json
from pathlib import Path
from typing import Any, List

import pytest

from apgi_framework.cli import APGIFrameworkCLI
from apgi_framework.config import config_manager

TEST_TYPES = [
    "primary",
    "consciousness-without-ignition",
    "threshold-insensitivity",
    "soma-bias",
]


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in an empty directory, without a configuration left over from another test."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_manager, "_config_manager", None)


def run_and_load(argv: List[str], prefix: str, config: Any = None) -> Any:
    """Run one command in the current directory and return the result file it wrote."""
    for old in Path("results").glob(f"{prefix}_*.json"):
        old.unlink()
    cli = APGIFrameworkCLI()
    args = cli.create_parser().parse_args(argv)
    cli.initialize_controller(config)
    try:
        if args.command == "run-batch":
            cli.run_batch_experiments(args)
        else:
            cli.run_individual_test(args)
    finally:
        cli.controller.shutdown_system()  # type: ignore[union-attr]
    (path,) = Path("results").glob(f"{prefix}_*.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    result.pop("timestamp", None)
    return result


@pytest.mark.parametrize("test_type", TEST_TYPES)
def test_run_test_completes_and_seed_reproduces(test_type: str) -> None:
    def run(seed: str) -> Any:
        argv = ["run-test", test_type, "--trials", "100", "--seed", seed]
        return run_and_load(argv, f"{test_type}_result")

    first = run("42")
    assert first == run("42")
    assert first != run("43")


def test_seed_from_the_configuration_file_is_used() -> None:
    config = Path("config.json").resolve()
    config.write_text(json.dumps({"experimental_config": {"random_seed": 42}}), encoding="utf-8")
    argv = ["run-test", "primary", "--trials", "100"]
    from_config = run_and_load(argv, "primary_result", str(config))
    assert from_config == run_and_load(argv + ["--seed", "42"], "primary_result")


def test_run_batch_completes_for_all_tests() -> None:
    result = run_and_load(["run-batch", "--all-tests"], "batch_results")
    assert set(result) == set(TEST_TYPES)
    assert not any("error" in r for r in result.values())


@pytest.mark.parametrize("template", ["default", "minimal", "comprehensive"])
def test_generated_config_matches_the_framework_defaults(template: str) -> None:
    from apgi_framework.config import APGIParameters

    cli = APGIFrameworkCLI()
    cli.setup_logging()
    argv = ["generate-config", "--template", template, "--output", "c.json"]
    cli.generate_configuration(cli.create_parser().parse_args(argv))
    params = json.loads(Path("c.json").read_text(encoding="utf-8"))["apgi_parameters"]
    defaults = APGIParameters()
    assert params == {name: getattr(defaults, name) for name in params}


def test_global_config_and_output_dir_reach_run_test() -> None:
    config = Path("config.json").resolve()
    config.write_text(json.dumps({"experimental_config": {"random_seed": 42}}), encoding="utf-8")
    command = ["run-test", "primary", "--trials", "100"]
    for options in (["--config", str(config), "--output-dir", "a"], ["--output-dir", "b"]):
        seed = [] if "--config" in options else ["--seed", "42"]
        with pytest.raises(SystemExit) as exit_info:
            APGIFrameworkCLI().run(options + command + seed)
        assert exit_info.value.code == 0
    rates = [
        json.loads(next(Path(d).glob("primary_result_*.json")).read_text(encoding="utf-8"))[
            "p_value"
        ]
        for d in ("a", "b")
    ]
    assert rates[0] == rates[1]
