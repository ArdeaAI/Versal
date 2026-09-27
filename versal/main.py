import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from versal.library import LibraryIntegrityError
from versal.trials.orchestrated_trial import OrchestratedTrial
from versal.utils.caffeinate import keep_awake
from versal.utils.config import Config
from versal.utils.logging import Logger
from versal.utils.pipelines import VALID_MACHINE_ENVS, Pipeline
from versal.utils.shutdown import EscapeShutdown, ForcedShutdown
from versal.utils.status import BOARD


def require_orchestrator(config: dict[str, Any]) -> None:
    """The orchestrated trial is the only run mode; fail fast on a config that cannot drive it."""
    if not config.get("orchestrator"):
        raise SystemExit("config has no [orchestrator] table; the default run config is configs/smoke.toml")


def configure_assess_pool(config: dict[str, Any]) -> None:
    """Create the direct strategy's process pool HERE, before the Pipeline builds the ClearML task.
    clearml.Task.init unconditionally patches os.fork/multiprocessing, and workers spawned afterward
    inherit CLEARML_PROC_MASTER_ID and stall attaching to the task instead of computing. Spawning the
    persistent workers first (clearml not yet imported) keeps them clean for the whole run."""
    from versal.utils.device import resolve_worker_count

    orchestrator = config.get("orchestrator", {})
    workers = resolve_worker_count(orchestrator.get("direct", {}).get("assess_workers", 0))
    if orchestrator and workers > 1:
        import torch

        from versal.evolution.evolver import create_assess_pool

        create_assess_pool(workers, orchestrator.get("library_dir", "library"))
        Logger.get_logger().info("assess pool: %d workers (1 torch thread each); main process torch threads: %d", workers, torch.get_num_threads())


def configure_precision(config: dict[str, Any]) -> None:
    """Opt-in TF32 for CUDA matmuls (`[run] tf32 = true`). TF32 truncates the mantissa during
    accumulation, so it changes numerics materially; the default stays full fp32."""
    if bool(config.get("tf32", False)):
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        Logger.get_logger().info("TF32 enabled for CUDA matmuls ([run] tf32 = true)")


def load_run_config(config_path: str | None, resume: str | None) -> Config:
    """Load a requested config, or the exact effective snapshot for an implicit resume."""

    if resume and config_path is None:
        run_dir = Path(resume)
        source_snapshot = run_dir / "config.toml"
        effective_snapshot = run_dir / "config.effective.json"
        if effective_snapshot.exists():
            restored = json.loads(effective_snapshot.read_text())
            if not isinstance(restored, dict):
                raise ValueError(f"invalid effective config snapshot: {effective_snapshot}")
            # Construct without parsing config.toml: an inherited leaf retains a relative `extends`
            # path that is intentionally invalid after the leaf is copied into the run directory.
            config = Config.__new__(Config)
            config.toml = Config._load_toml()
            config.current = restored
            if source_snapshot.exists():
                payload = source_snapshot.read_bytes()
                config.current["config_path"] = str(source_snapshot)
                config.current["config_sha256"] = hashlib.sha256(payload).hexdigest()
            return config
        return Config(conf_path=source_snapshot if source_snapshot.exists() else None)
    return Config(conf_path=config_path)


def _parse_bool(value: str) -> bool:
    """
    Parse explicit CLI booleans without treating the string "false" as truthy.
    """

    normalized = value.lower()
    if normalized not in {"true", "false"}:
        raise argparse.ArgumentTypeError("expected true or false")
    return normalized == "true"


def main() -> None:
    parser = argparse.ArgumentParser(description="Versal: the orchestrated overmind evolver on the Icarus ladder.")
    parser.add_argument("--config", type=str, default=None, help="Path to a run config (defaults to configs/smoke.toml).")
    parser.add_argument("--resume", type=str, default=None, help="Resume a run from its directory (e.g. results/<ts>_orchestrated).")
    parser.add_argument("--seed", type=int, default=None, help="Override [run] seed (the multi-seed matrix driver's seam; the config file stays frozen).")
    parser.add_argument("--library-dir", type=str, default=None, help="Override [orchestrator] library_dir (cold/warm arms without editing the config).")
    parser.add_argument("--machine", choices=sorted(VALID_MACHINE_ENVS), default=None, help="Override [run] machine for this run without editing the selected profile.")
    clearml = parser.add_mutually_exclusive_group()
    clearml.add_argument("--clearml", dest="clearml", action="store_true", help="Enable ClearML telemetry for this run.")
    clearml.add_argument("--no-clearml", dest="clearml", action="store_false", help="Disable ClearML telemetry for this run.")
    parser.set_defaults(clearml=None)
    parser.add_argument("--verbose", action="store_true", help="Keep individual stage messages and operational diagnostics in the console history.")
    parser.add_argument(
        "--caffeinate",
        type=_parse_bool,
        nargs="?",
        const=True,
        default=True,
        metavar="true|false",
        help="Prevent idle system sleep on macOS (default: true; ignored on other platforms). Use --caffeinate=false to disable.",
    )
    args = parser.parse_args()
    Logger.configure(verbose=args.verbose)

    config = load_run_config(args.config, args.resume)
    require_orchestrator(config.current)
    if args.resume:
        config.current["resume"] = args.resume
    if args.seed is not None:
        config.current["seed"] = args.seed
    if args.library_dir is not None:
        config.current["orchestrator"]["library_dir"] = args.library_dir
    if args.machine is not None:
        config.current["machine_env"] = args.machine
    if args.clearml is not None:
        config.current["clearml_run"] = args.clearml
    from versal.evolution.evolver import close_assess_pools

    with EscapeShutdown(lambda: BOARD.event("Stop requested · saving at the next safe boundary · Ctrl-C again forces exit")):
        try:
            with keep_awake(enabled=args.caffeinate):
                try:
                    configure_precision(config.current)
                    configure_assess_pool(config.current)
                    logger = Logger.get_logger()
                    pipe = Pipeline(config.current, load_data=False)
                    logger.debug("pipeline: %s", pipe.get_pipeline_info())
                    pipe.add_trial(OrchestratedTrial)
                    pipe.run_task()
                    close_assess_pools()
                except BaseException:
                    close_assess_pools(force=True)
                    raise
        except ForcedShutdown:
            raise SystemExit(130) from None
        except LibraryIntegrityError as error:
            raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
