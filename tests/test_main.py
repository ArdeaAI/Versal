"""
main() runs the orchestrated trial only; a config that cannot drive it is a startup error.
"""

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from versal import main as main_module
from versal.library import LibraryIntegrityError
from versal.main import load_run_config, require_orchestrator
from versal.utils.config import Config
from versal.utils.shutdown import ForcedShutdown


@pytest.fixture(autouse=True)
def sleep_guard(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """
    CLI tests must not change the host's sleep behavior.
    """

    @contextmanager
    def guard(*, enabled: bool) -> Iterator[None]:
        yield

    mocked = Mock(side_effect=guard)
    monkeypatch.setattr(main_module, "keep_awake", mocked)
    return mocked


@pytest.fixture
def cli_run(monkeypatch: pytest.MonkeyPatch, sleep_guard: Mock) -> SimpleNamespace:
    current = {"orchestrator": {"evolve": ["direct"]}}
    events: list[str] = []

    @contextmanager
    def guard(*, enabled: bool) -> Iterator[None]:
        events.append("sleep-start")
        try:
            yield
        finally:
            events.append("sleep-stop")

    sleep_guard.side_effect = guard
    load_config = Mock(return_value=SimpleNamespace(current=current))
    start_pool = Mock(side_effect=lambda _config: events.append("workers-start"))
    close_pool = Mock(side_effect=lambda force=False: events.append("workers-force-stop" if force else "workers-stop"))
    pipeline = SimpleNamespace(
        get_pipeline_info=lambda: "{}",
        add_trial=lambda *_args: None,
        run_task=Mock(side_effect=lambda: events.append("run")),
    )
    monkeypatch.setattr(main_module, "load_run_config", load_config)
    monkeypatch.setattr(main_module, "configure_precision", lambda _config: None)
    monkeypatch.setattr(main_module, "configure_assess_pool", start_pool)
    monkeypatch.setattr("versal.evolution.evolver.close_assess_pools", close_pool)
    monkeypatch.setattr(main_module, "Pipeline", lambda *_args, **_kwargs: pipeline)
    monkeypatch.setattr(main_module.Logger, "configure", lambda **_kwargs: None)
    monkeypatch.setattr(main_module.Logger, "get_logger", lambda: Mock())
    return SimpleNamespace(current=current, events=events, load_config=load_config, start_pool=start_pool, close_pool=close_pool, pipeline=pipeline)


def test_missing_orchestrator_table_is_a_startup_error():
    with pytest.raises(SystemExit, match=r"\[orchestrator\]"):
        require_orchestrator({"orchestrator": {}, "schedule": {"kind": "interleave_rungs"}})


def test_default_config_drives_the_orchestrated_trial():
    config = Config()  # resolves the fast smoke profile
    require_orchestrator(config.current)
    assert config.current["orchestrator"].get("evolve")
    assert config.current["config_path"] == str(Config.DEFAULT_CONFIG)


@pytest.mark.parametrize("phase", ["startup", "running"])
def test_library_integrity_failure_exits_with_recovery_message(monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    message = "Library is incomplete; restore a complete backup or use --library-dir <new-directory>."

    def fail(*_args) -> None:
        raise LibraryIntegrityError(message)

    pipeline = SimpleNamespace(
        get_pipeline_info=lambda: "{}",
        add_trial=fail if phase == "startup" else lambda *_args: None,
        run_task=fail if phase == "running" else lambda: None,
    )
    monkeypatch.setattr(main_module, "Pipeline", lambda *_args, **_kwargs: pipeline)
    monkeypatch.setattr(main_module, "configure_assess_pool", lambda _config: None)
    monkeypatch.setattr(sys, "argv", ["app"])

    with pytest.raises(SystemExit) as failure:
        main_module.main()

    assert str(failure.value) == message
    assert failure.value.__suppress_context__


def test_implicit_resume_uses_effective_run_snapshot(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    source = b'extends = "../configs/missing-after-snapshot.toml"\n'
    (run_dir / "config.toml").write_bytes(source)
    effective = Config().current
    effective["seed"] = 19
    effective["orchestrator"]["library_dir"] = "results/matrix/cold"
    (run_dir / "config.effective.json").write_text(json.dumps(effective))

    restored = load_run_config(None, str(run_dir))

    assert restored.current["seed"] == 19
    assert restored.current["orchestrator"]["library_dir"] == "results/matrix/cold"
    assert restored.current["config_path"] == str(run_dir / "config.toml")


@pytest.mark.parametrize(
    ("clearml_default", "clearml_flag", "expected_clearml"),
    [(False, "--clearml", True), (True, "--no-clearml", False)],
)
def test_cli_machine_and_clearml_overrides_reach_pipeline_without_starting_trial(
    monkeypatch: pytest.MonkeyPatch,
    clearml_default: bool,
    clearml_flag: str,
    expected_clearml: bool,
) -> None:
    captured: dict[str, Any] = {"run_task": 0}
    current = {
        "machine_env": "MonadMetal",
        "clearml_run": clearml_default,
        "orchestrator": {"library_dir": "library", "evolve": ["direct"]},
    }

    def fake_load_run_config(config_path: str | None, resume: str | None):
        captured["config_path"] = config_path
        captured["resume"] = resume
        return SimpleNamespace(current=current)

    class FakePipeline:
        def __init__(self, config: dict[str, Any], load_data: bool = False) -> None:
            captured["pipeline_config"] = dict(config)
            captured["load_data"] = load_data

        def get_pipeline_info(self) -> str:
            return "{}"

        def add_trial(self, trial_class: type) -> None:
            captured["trial_class"] = trial_class

        def run_task(self) -> list[dict[str, Any]]:
            captured["run_task"] += 1
            return []

    monkeypatch.setattr(main_module, "load_run_config", fake_load_run_config)
    monkeypatch.setattr(main_module, "configure_precision", lambda _config: None)
    monkeypatch.setattr(main_module, "configure_assess_pool", lambda _config: None)
    monkeypatch.setattr(main_module, "Pipeline", FakePipeline)
    monkeypatch.setattr(main_module.Logger, "configure", lambda **_values: None)
    monkeypatch.setattr(main_module.Logger, "get_logger", lambda: SimpleNamespace(debug=lambda *_args: None))
    monkeypatch.setattr(
        sys,
        "argv",
        ["app", "--config", "configs/canary-lattice.toml", "--machine", "LocalLatticeCUDA", clearml_flag],
    )

    main_module.main()

    assert captured["config_path"] == "configs/canary-lattice.toml"
    assert captured["resume"] is None
    assert captured["pipeline_config"]["machine_env"] == "LocalLatticeCUDA"
    assert captured["pipeline_config"]["clearml_run"] is expected_clearml
    assert captured["load_data"] is False
    assert captured["trial_class"] is main_module.OrchestratedTrial
    assert captured["run_task"] == 1


@pytest.mark.parametrize(
    ("flags", "enabled", "resume"),
    [
        ([], True, None),
        (["--caffeinate"], True, None),
        (["--caffeinate=true"], True, None),
        (["--caffeinate=false"], False, None),
        (["--caffeinate", "TrUe"], True, None),
        (["--caffeinate", "FaLsE"], False, None),
        (["--resume", "saved-run"], True, "saved-run"),
        (["--resume", "saved-run", "--caffeinate=false"], False, "saved-run"),
    ],
)
def test_caffeinate_cli_is_per_invocation(
    monkeypatch: pytest.MonkeyPatch, cli_run: SimpleNamespace, sleep_guard: Mock, flags: list[str], enabled: bool, resume: str | None
) -> None:
    monkeypatch.setattr(sys, "argv", ["app", *flags])

    main_module.main()

    sleep_guard.assert_called_once_with(enabled=enabled)
    cli_run.load_config.assert_called_once_with(None, resume)
    assert "caffeinate" not in cli_run.current
    assert cli_run.events == ["sleep-start", "workers-start", "run", "workers-stop", "sleep-stop"]


@pytest.mark.parametrize("value", ["yes", "0", ""])
def test_invalid_caffeinate_value_is_an_argument_error(monkeypatch: pytest.MonkeyPatch, capsys, cli_run: SimpleNamespace, sleep_guard: Mock, value: str) -> None:
    monkeypatch.setattr(sys, "argv", ["app", f"--caffeinate={value}"])

    with pytest.raises(SystemExit) as failure:
        main_module.main()

    assert failure.value.code == 2
    assert "expected true or false" in capsys.readouterr().err
    cli_run.load_config.assert_not_called()
    sleep_guard.assert_not_called()


@pytest.mark.parametrize("phase", ["startup", "running", "cleanup"])
@pytest.mark.parametrize("error_type", [RuntimeError, ForcedShutdown])
def test_sleep_guard_outlasts_worker_cleanup_on_failure(monkeypatch: pytest.MonkeyPatch, cli_run: SimpleNamespace, phase: str, error_type: type[BaseException]) -> None:
    error = error_type()

    def fail(*_args, **_kwargs) -> None:
        raise error

    def close_pool(force: bool = False) -> None:
        if not force:
            raise error
        cli_run.events.append("workers-force-stop")

    if phase == "startup":
        cli_run.start_pool.side_effect = fail
    elif phase == "running":
        cli_run.pipeline.run_task.side_effect = fail
    else:
        cli_run.close_pool.side_effect = close_pool
    monkeypatch.setattr(sys, "argv", ["app"])

    with pytest.raises(SystemExit if error_type is ForcedShutdown else error_type) as failure:
        main_module.main()

    if error_type is ForcedShutdown:
        assert isinstance(failure.value, SystemExit)
        assert failure.value.code == 130
    else:
        assert failure.value is error
    cli_run.close_pool.assert_called_with(force=True)
    assert cli_run.events[0] == "sleep-start"
    assert cli_run.events[-2:] == ["workers-force-stop", "sleep-stop"]
