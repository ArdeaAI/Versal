"""
Sleep inhibition is optional, macOS-only, and owned by the main run's lifetime.
"""

import os
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from versal.utils import caffeinate
from versal.utils.shutdown import ForcedShutdown


@pytest.fixture
def helper(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    process = Mock(spec=subprocess.Popen)
    process.wait.return_value = 0
    spawn = Mock(return_value=process)
    logger = Mock()
    monkeypatch.setattr(caffeinate, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(caffeinate.subprocess, "Popen", spawn)
    monkeypatch.setattr(caffeinate.Logger, "get_logger", lambda: logger)
    return SimpleNamespace(process=process, spawn=spawn, logger=logger)


def test_mac_inhibits_only_idle_sleep_and_survives_terminal_interrupts(helper: SimpleNamespace) -> None:
    with caffeinate.keep_awake():
        helper.spawn.assert_called_once_with(
            ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        helper.process.terminate.assert_not_called()

    helper.process.terminate.assert_called_once_with()
    helper.process.wait.assert_called_once_with(timeout=1.0)
    helper.process.kill.assert_not_called()
    helper.logger.warning.assert_not_called()


@pytest.mark.parametrize(("platform", "enabled"), [("darwin", False), ("linux", True), ("win32", True)])
def test_disabled_or_unsupported_is_a_quiet_noop(monkeypatch: pytest.MonkeyPatch, helper: SimpleNamespace, platform: str, enabled: bool) -> None:
    monkeypatch.setattr(caffeinate.sys, "platform", platform)

    with caffeinate.keep_awake(enabled=enabled):
        pass

    helper.spawn.assert_not_called()
    helper.logger.warning.assert_not_called()


@pytest.mark.parametrize("error", [FileNotFoundError("missing"), PermissionError("denied")])
def test_launch_failure_warns_once_and_allows_the_run(helper: SimpleNamespace, error: OSError) -> None:
    helper.spawn.side_effect = error
    ran = False

    with caffeinate.keep_awake():
        ran = True

    assert ran
    helper.logger.warning.assert_called_once()
    assert "continuing the run" in helper.logger.warning.call_args.args[0]
    helper.process.terminate.assert_not_called()


def test_launch_failure_does_not_obscure_a_later_run_error(helper: SimpleNamespace) -> None:
    helper.spawn.side_effect = FileNotFoundError("missing")
    error = RuntimeError("run failed")

    with pytest.raises(RuntimeError) as failure:
        with caffeinate.keep_awake():
            raise error

    assert failure.value is error
    assert failure.value.__context__ is None
    helper.logger.warning.assert_called_once()


@pytest.mark.parametrize("error", [RuntimeError("run failed"), ForcedShutdown(), SystemExit(130), KeyboardInterrupt()])
def test_exception_releases_helper_and_preserves_the_original_error(helper: SimpleNamespace, error: BaseException) -> None:
    with pytest.raises(type(error)) as failure:
        with caffeinate.keep_awake():
            raise error

    assert failure.value is error
    helper.process.terminate.assert_called_once_with()
    helper.process.wait.assert_called_once_with(timeout=1.0)


@pytest.mark.parametrize("already_exited", [False, True])
def test_cleanup_reaps_an_already_exited_helper(helper: SimpleNamespace, already_exited: bool) -> None:
    if already_exited:
        helper.process.terminate.side_effect = ProcessLookupError()

    with caffeinate.keep_awake():
        pass

    helper.process.wait.assert_called_once_with(timeout=1.0)
    helper.logger.warning.assert_not_called()


def test_slow_helper_is_killed_and_reaped_with_bounded_waits(helper: SimpleNamespace) -> None:
    helper.process.wait.side_effect = [subprocess.TimeoutExpired("caffeinate", 1.0), 0]

    with caffeinate.keep_awake():
        pass

    assert helper.process.mock_calls == [call.terminate(), call.wait(timeout=1.0), call.kill(), call.wait(timeout=1.0)]
    helper.logger.warning.assert_not_called()


@pytest.mark.parametrize("cleanup_error", [OSError("wait failed"), subprocess.TimeoutExpired("caffeinate", 1.0)])
@pytest.mark.parametrize("run_error", [None, RuntimeError("original run failure")])
def test_cleanup_failure_warns_without_changing_run_outcome(helper: SimpleNamespace, cleanup_error: BaseException, run_error: BaseException | None) -> None:
    helper.process.wait.side_effect = cleanup_error

    if run_error is None:
        with caffeinate.keep_awake():
            pass
    else:
        with pytest.raises(type(run_error)) as failure:
            with caffeinate.keep_awake():
                raise run_error
        assert failure.value is run_error

    helper.logger.warning.assert_called_once()
