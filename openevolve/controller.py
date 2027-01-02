"""
Main controller for OpenEvolve
"""

import asyncio
import copy
import json
import logging
import math
import os
import shutil
import signal
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from openevolve.config import Config, load_config
from openevolve.database import Program, ProgramDatabase
from openevolve.evaluator import Evaluator
from openevolve.evolution_trace import EvolutionTracer
from openevolve.llm.ensemble import LLMEnsemble
from openevolve.population import PopulationStrategy
from openevolve.process_parallel import ProcessParallelController, meets_target_score
from openevolve.prompt.sampler import PromptSampler
from openevolve.selection import IslandSelector
from openevolve.utils.code_utils import extract_code_language
from openevolve.utils.format_utils import format_improvement_safe, format_metrics_safe
from openevolve.utils.logging_utils import (
    LoggerPrefixFilter,
    RunIsolationFilter,
    current_run_id,
)
from openevolve.utils.metrics_utils import safe_numeric_average

logger = logging.getLogger(__name__)


def _frontier_metrics(value: Any) -> Any:
    """Represent missing numeric values as JSON null without changing stored metrics."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _frontier_metrics(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_frontier_metrics(item) for item in value]
    return value


class EvolutionFailedError(RuntimeError):
    """Raised when every iteration of a run failed without producing a candidate
    program, e.g. because the LLM endpoint is unreachable (issue #288)"""


class OpenEvolve:
    """
    Main controller for OpenEvolve

    Orchestrates the evolution process, coordinating between the prompt sampler,
    LLM ensemble, evaluator, and program database.

    Features:
    - Tracks the absolute best program across evolution steps
    - Ensures the best solution is not lost during the MAP-Elites process
    - Always includes the best program in the selection process for inspiration
    - Maintains detailed logs and metadata about improvements
    """

    def __init__(
        self,
        initial_program_path: str,
        evaluation_file: str,
        config: Config,
        output_dir: Optional[str] = None,
        island_selector: Optional[IslandSelector] = None,
        population_strategy: Optional[PopulationStrategy] = None,
    ):
        # Load configuration (loaded in main_async)
        self.config = self._own_config(config)
        self.island_selector = island_selector
        # A Config built in code never passes through Config.from_dict, so validate here too
        self.config.validate_evolution_mode()
        self.config.resolve_system_message()

        # Set up output directory
        self.output_dir = output_dir or os.path.join(
            os.path.dirname(initial_program_path), "openevolve_output"
        )
        os.makedirs(self.output_dir, exist_ok=True)

        # Generate unique run ID to isolate log handlers for concurrent or sequential runs (#295)
        self.run_id = uuid.uuid4().hex[:8]
        self._log_handlers: List[logging.Handler] = []
        self._log_file: Optional[str] = None

        # Set up logging within this run's context so startup logs are captured by this run
        token = current_run_id.set(self.run_id)
        try:
            self._setup_logging()
        finally:
            current_run_id.reset(token)

        # Manual mode queue lives in <openevolve_output>/manual_tasks_queue
        self._setup_manual_mode_queue()

        # Set random seed for reproducibility if specified
        if self.config.random_seed is not None:
            import hashlib
            import random

            import numpy as np

            # Set global random seeds
            random.seed(self.config.random_seed)
            np.random.seed(self.config.random_seed)

            # Create hash-based seeds for different components. md5 is used only to
            # derive a deterministic RNG seed from the configured seed, not for any
            # security purpose; usedforsecurity=False documents that intent.
            base_seed = str(self.config.random_seed).encode("utf-8")
            llm_seed = int(
                hashlib.md5(base_seed + b"llm", usedforsecurity=False).hexdigest()[:8], 16
            ) % (2**31)

            # Propagate seed to LLM configurations
            self.config.llm.random_seed = llm_seed
            for model_cfg in self.config.llm.models:
                if not hasattr(model_cfg, "random_seed") or model_cfg.random_seed is None:
                    model_cfg.random_seed = llm_seed
            for model_cfg in self.config.llm.evaluator_models:
                if not hasattr(model_cfg, "random_seed") or model_cfg.random_seed is None:
                    model_cfg.random_seed = llm_seed

            logger.info(f"Set random seed to {self.config.random_seed} for reproducibility")
            logger.debug(f"Generated LLM seed: {llm_seed}")

        # Load initial program
        self.initial_program_path = initial_program_path
        self.initial_program_code = self._load_initial_program()
        if len(self.initial_program_code) > self.config.max_code_length:
            logger.warning(
                f"Initial program length ({len(self.initial_program_code)} chars) exceeds "
                f"config.max_code_length ({self.config.max_code_length}); "
                "children longer than max_code_length will be rejected pre-evaluation."
            )
        if not self.config.language:
            self.config.language = extract_code_language(self.initial_program_code)

        # Extract file extension from initial program
        self.file_extension = os.path.splitext(initial_program_path)[1]
        if not self.file_extension:
            # Default to .py if no extension found
            self.file_extension = ".py"
        else:
            # Make sure it starts with a dot
            if not self.file_extension.startswith("."):
                self.file_extension = f".{self.file_extension}"

        # Load per-island initial programs (island 0 always starts from the initial program).
        # Validate again: a Config built in code never passes through Config.from_dict
        self.config.database.validate_island_initial_programs()
        self.island_initial_program_codes: Dict[int, str] = {}
        for island_idx, seed_path in enumerate(self.config.database.island_initial_programs):
            if seed_path is None:
                continue
            if not os.path.isfile(seed_path):
                raise FileNotFoundError(
                    f"database.island_initial_programs[{island_idx}] '{seed_path}' does not exist"
                )
            if Path(seed_path).suffix != Path(initial_program_path).suffix:
                logger.warning(
                    f"Initial program for island {island_idx} '{seed_path}' has a different "
                    f"extension than '{initial_program_path}'"
                )
            with open(seed_path, "r", encoding="utf-8") as f:
                seed_code = f.read()
            if len(seed_code) > self.config.max_code_length:
                logger.warning(
                    f"Island {island_idx} initial program length ({len(seed_code)} chars) "
                    f"exceeds config.max_code_length ({self.config.max_code_length}); "
                    "children longer than max_code_length will be rejected pre-evaluation."
                )
            self.island_initial_program_codes[island_idx] = seed_code

        # Set the file_suffix in config (can be overridden in YAML)
        if not hasattr(self.config, "file_suffix") or self.config.file_suffix == ".py":
            self.config.file_suffix = self.file_extension

        # Initialize components
        if (
            self.config.llm.adaptive_ensemble is not None
            and self.config.llm.adaptive_ensemble.is_enabled
        ):
            self.llm_ensemble = LLMEnsemble(
                self.config.llm.models,
                adaptive_config=self.config.llm.adaptive_ensemble,
            )
            self.bandit_scheduler = self.llm_ensemble.bandit_scheduler
        else:
            self.llm_ensemble = LLMEnsemble(self.config.llm.models)
            self.bandit_scheduler = None
        self.llm_evaluator_ensemble = LLMEnsemble(self.config.llm.evaluator_models)

        self.prompt_sampler = PromptSampler(self.config.prompt)
        self.evaluator_prompt_sampler = PromptSampler(self.config.prompt)
        self.evaluator_prompt_sampler.set_templates("evaluator_system_message")

        # Pass random seed to database if specified
        if self.config.random_seed is not None:
            self.config.database.random_seed = self.config.random_seed

        # Keep parent-side novelty checks isolated from the adaptive bandit scheduler
        # so novelty-judge LLM calls never mutate arm selection counts or bandit RNG,
        # matching worker-side _worker_novelty_llm (which is also a static ensemble).
        if self.bandit_scheduler is not None:
            self.config.database.novelty_llm = LLMEnsemble(self.config.llm.models)
        else:
            self.config.database.novelty_llm = self.llm_ensemble
        self.database = ProgramDatabase(
            self.config.database, population_strategy=population_strategy
        )

        self.evaluator = Evaluator(
            self.config.evaluator,
            evaluation_file,
            self.llm_evaluator_ensemble,
            self.evaluator_prompt_sampler,
            database=self.database,
            suffix=Path(self.initial_program_path).suffix,
        )
        self.evaluation_file = evaluation_file
        if self.config.evaluator.memory_limit_mb and self.config.evaluator.isolation == "none":
            logger.warning(
                "evaluator.memory_limit_mb has no effect without evaluator.isolation: process"
            )

        logger.info(f"Initialized OpenEvolve with {initial_program_path}")

        # Initialize evolution tracer
        if self.config.evolution_trace.enabled:
            trace_output_path = self.config.evolution_trace.output_path
            if not trace_output_path:
                # Default to output_dir/evolution_trace.{format}
                trace_output_path = os.path.join(
                    self.output_dir, f"evolution_trace.{self.config.evolution_trace.format}"
                )

            self.evolution_tracer = EvolutionTracer(
                output_path=trace_output_path,
                format=self.config.evolution_trace.format,
                include_code=self.config.evolution_trace.include_code,
                include_prompts=self.config.evolution_trace.include_prompts,
                include_failures=self.config.evolution_trace.include_failures,
                enabled=True,
                buffer_size=self.config.evolution_trace.buffer_size,
                compress=self.config.evolution_trace.compress,
            )
            logger.info(f"Evolution tracing enabled: {trace_output_path}")
        else:
            self.evolution_tracer = None

        # Initialize improved parallel processing components
        self.parallel_controller = None

    @staticmethod
    def _own_config(config: Config) -> Config:
        """Copy the parts of the config that this run fills in, such as the detected
        language, the file suffix and the derived seeds, so that they do not become
        explicit settings of the next run with the same config.
        """
        config = copy.copy(config)
        config.prompt = copy.copy(config.prompt)
        config.database = copy.copy(config.database)
        config.llm = copy.copy(config.llm)
        config.llm.models = [copy.copy(model) for model in config.llm.models]
        config.llm.evaluator_models = [copy.copy(model) for model in config.llm.evaluator_models]
        return config

    def _setup_logging(self) -> None:
        """Set up per-run logging attached to the 'openevolve' package logger.

        Attaching handlers to the 'openevolve' package logger with propagate=False
        rather than the global root logger prevents polluting the host application's
        logging namespace. A RunIsolationFilter ensures that each handler only
        processes log records generated within this instance's execution context,
        preventing duplicate console output and cross-written log files when multiple
        OpenEvolve instances run in parallel (GitHub issue #295).
        """
        log_dir = self.config.log_dir or os.path.join(self.output_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)

        # Target the 'openevolve' package logger rather than the root logger (#295)
        pkg_logger = logging.getLogger("openevolve")
        pkg_logger.setLevel(getattr(logging, self.config.log_level))
        pkg_logger.propagate = False

        # Per-run isolation filter matching this controller instance's run_id
        run_filter = RunIsolationFilter(self.run_id)

        # Optional prefix for all logger names (issue #290): rewriting
        # record.name at the handler level means every downstream module
        # logger (created via logging.getLogger(__name__)) is prefixed too.
        prefix_filter = None
        if self.config.logger_prefix:
            prefix_filter = LoggerPrefixFilter(self.config.logger_prefix)

        # Add file handler
        log_file = os.path.join(log_dir, f"openevolve_{time.strftime('%Y%m%d_%H%M%S')}.log")
        self._log_file = log_file
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        file_handler.addFilter(run_filter)
        if prefix_filter is not None:
            file_handler.addFilter(prefix_filter)
        pkg_logger.addHandler(file_handler)
        self._log_handlers.append(file_handler)

        # Add console handler
        console_handler = logging.StreamHandler()
        console_format = "%(asctime)s - %(levelname)s - %(message)s"
        if prefix_filter is not None:
            # Include the (prefixed) logger name so console output is
            # distinguishable across runs as well; default format is unchanged.
            console_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            console_handler.addFilter(prefix_filter)
        console_handler.setFormatter(logging.Formatter(console_format))
        console_handler.addFilter(run_filter)
        pkg_logger.addHandler(console_handler)
        self._log_handlers.append(console_handler)

        logger.info(f"Logging to {log_file}")

    def _cleanup_logging(self) -> None:
        """Remove and close all logging handlers registered for this instance.

        Detaches handlers from the 'openevolve' package logger and closes their
        underlying file streams, releasing resources and avoiding file locking contention (#295).
        """
        pkg_logger = logging.getLogger("openevolve")
        for handler in list(getattr(self, "_log_handlers", [])):
            try:
                pkg_logger.removeHandler(handler)
                handler.close()
            except Exception:
                pass
        self._log_handlers = []

    def close(self) -> None:
        """Release resources including evolution tracer and logging handlers."""
        if hasattr(self, "evolution_tracer") and self.evolution_tracer:
            try:
                self.evolution_tracer.close()
            except Exception:
                pass
        self._cleanup_logging()

    def __del__(self) -> None:
        """Ensure logging handlers are closed if instance is garbage collected."""
        try:
            self._cleanup_logging()
        except Exception:
            pass

    def _setup_manual_mode_queue(self) -> None:
        """
        Set up manual task queue directory if llm.manual_mode is enabled

        Queue directory is always:
          <openevolve_output>/manual_tasks_queue

        The directory is cleared on controller start so the UI shows only tasks
        from the current run (no stale tasks after restart)
        """
        if not bool(getattr(self.config.llm, "manual_mode", False)):
            return

        qdir = Path(self.output_dir).expanduser().resolve() / "manual_tasks_queue"

        # Clear stale tasks from previous runs
        if qdir.exists():
            shutil.rmtree(qdir)
        qdir.mkdir(parents=True, exist_ok=True)

        # Inject runtime-only queue dir into configs
        self.config.llm._manual_queue_dir = str(qdir)
        for model_cfg in self.config.llm.models:
            model_cfg._manual_queue_dir = str(qdir)
        for model_cfg in self.config.llm.evaluator_models:
            model_cfg._manual_queue_dir = str(qdir)

        logger.info(f"Manual mode enabled. Queue dir: {qdir}")

    def _load_initial_program(self) -> str:
        """Load the initial program from file"""
        with open(self.initial_program_path, "r", encoding="utf-8") as f:
            return f.read()

    async def _add_initial_program(
        self, code: str, iteration: int, target_island: Optional[int] = None
    ) -> Program:
        """Evaluate a starting program, add it to the database, and store its artifacts"""
        program_id = str(uuid.uuid4())

        # Evaluate the initial program
        metrics = await self.evaluator.evaluate_program(code, program_id)

        program = Program(
            id=program_id,
            code=code,
            changes_description=self.config.prompt.initial_changes_description,
            language=self.config.language,
            metrics=metrics,
            iteration_found=iteration,
        )

        if self.database.add(program, target_island=target_island) is None:
            logger.warning(
                f"Population strategy rejected the initial program for island {target_island}"
            )
            return program

        # Check for and store artifacts from initial program
        artifacts = self.evaluator.get_pending_artifacts(program_id)
        if artifacts:
            self.database.store_artifacts(program_id, artifacts)
            logger.info(f"Stored artifacts for initial program")

        return program

    async def run(
        self,
        iterations: Optional[int] = None,
        target_score: Optional[float] = None,
        checkpoint_path: Optional[str] = None,
    ) -> Optional[Program]:
        """
        Run the evolution process with improved parallel processing

        Args:
            iterations: Maximum number of iterations (uses config if None)
            target_score: Target score to reach (continues until reached if specified)
            checkpoint_path: Path to resume from checkpoint

        Returns:
            Best program found

        Raises:
            FileNotFoundError: If checkpoint_path is given but does not exist
            EvolutionFailedError: If iterations ran but none produced a candidate program
        """
        # Ensure run_id exists even if instance was created without __init__ (e.g. in tests)
        if not hasattr(self, "run_id") or not self.run_id:
            self.run_id = uuid.uuid4().hex[:8]
        if not hasattr(self, "_log_handlers"):
            self._log_handlers = []

        # If handlers were cleaned up or never initialized, set up logging for this run
        if not self._log_handlers:
            self._setup_logging()

        # Activate this instance's run ID in context so downstream logs are routed to our handlers
        token = current_run_id.set(self.run_id)
        try:
            return await self._run_evolution(iterations, target_score, checkpoint_path)
        finally:
            current_run_id.reset(token)
            self._cleanup_logging()

    async def _run_evolution(
        self,
        iterations: Optional[int] = None,
        target_score: Optional[float] = None,
        checkpoint_path: Optional[str] = None,
    ) -> Optional[Program]:
        """Internal evolution loop execution under active run context."""
        max_iterations = self.config.max_iterations if iterations is None else iterations
        # Determine starting iteration
        start_iteration = 0
        if checkpoint_path:
            self._load_checkpoint(checkpoint_path)
            start_iteration = self.database.last_iteration + 1
            logger.info(f"Resuming from checkpoint at iteration {start_iteration}")
        else:
            start_iteration = self.database.last_iteration

        # Only add initial program if starting fresh (not resuming from checkpoint)
        should_add_initial = (
            start_iteration == 0
            and len(self.database.programs) == 0
            and not any(
                p.code == self.initial_program_code for p in self.database.programs.values()
            )
        )

        if should_add_initial:
            logger.info("Adding initial program to database")
            initial_program = await self._add_initial_program(
                self.initial_program_code, start_iteration
            )
            initial_metrics = initial_program.metrics

            for island_idx, seed_code in self.island_initial_program_codes.items():
                logger.info(f"Adding initial program for island {island_idx} to database")
                await self._add_initial_program(seed_code, start_iteration, island_idx)

            # Check if combined_score is present in the metrics
            if "combined_score" not in initial_metrics:
                # Calculate average of numeric metrics
                numeric_metrics = [
                    v
                    for v in initial_metrics.values()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                ]
                if numeric_metrics:
                    avg_score = safe_numeric_average(initial_metrics)
                    logger.warning(
                        f"⚠️  No 'combined_score' metric found in evaluation results. "
                        f"Using average of all numeric metrics ({avg_score:.4f}) for evolution guidance. "
                        f"For better evolution results, please modify your evaluator to return a 'combined_score' "
                        f"metric that properly weights different aspects of program performance."
                    )
        else:
            logger.info(
                f"Skipping initial program addition (resuming from iteration {start_iteration} "
                f"with {len(self.database.programs)} existing programs)"
            )

        if self.config.evaluator.isolation == "process":
            # From here on the workers evaluate, each with a process of its own
            self.evaluator.close()

        # Initialize improved parallel processing
        previous_signal_handlers = {}
        try:
            if target_score is not None:
                best = self.database.get_best_program()
                if best is not None and meets_target_score(best.metrics, target_score):
                    logger.info("Target score %s already reached by %s", target_score, best.id)
                    self._save_best_program(best)
                    return best

            parallel_kwargs: Dict[str, Any] = {
                "file_suffix": self.config.file_suffix,
                "island_selector": self.island_selector,
                "log_file": getattr(self, "_log_file", None),
                "run_id": self.run_id,
            }
            if self.bandit_scheduler is not None:
                parallel_kwargs["bandit_scheduler"] = self.bandit_scheduler
            self.parallel_controller = ProcessParallelController(
                self.config,
                self.evaluation_file,
                self.database,
                self.evolution_tracer,
                **parallel_kwargs,
            )

            # Set up signal handlers for graceful shutdown
            def signal_handler(signum, frame):
                logger.info(f"Received signal {signum}, initiating graceful shutdown...")
                self.parallel_controller.request_shutdown()

                # Set up a secondary handler for immediate exit if user presses Ctrl+C again
                def force_exit_handler(signum, frame):
                    logger.info("Force exit requested - terminating immediately")
                    import sys

                    sys.exit(0)

                signal.signal(signal.SIGINT, force_exit_handler)

            # Library callers can run evolution in a thread pool. Python allows
            # only the main thread to install process signal handlers.
            if threading.current_thread() is threading.main_thread():
                for signum in (signal.SIGINT, signal.SIGTERM):
                    previous_signal_handlers[signum] = signal.signal(signum, signal_handler)

            self.parallel_controller.start()

            # When starting from iteration 0, we've already done the initial program evaluation
            # So we need to adjust the start_iteration for the actual evolution
            evolution_start = start_iteration
            evolution_iterations = max_iterations

            # If we just added the initial program at iteration 0, start evolution from iteration 1
            if should_add_initial and start_iteration == 0:
                evolution_start = 1
                # User expects max_iterations evolutionary iterations AFTER the initial program
                # So we don't need to reduce evolution_iterations

            # Run evolution with improved parallel processing and checkpoint callback
            await self._run_evolution_with_checkpoints(
                evolution_start, evolution_iterations, target_score
            )

            # A run where nothing was generated must not end looking like a run that
            # simply found nothing better than the seed (issue #288)
            if self.parallel_controller.produced_no_candidates:
                raise EvolutionFailedError(
                    f"Evolution failed: 0/{self.parallel_controller.completed_iterations} "
                    f"iterations produced a candidate program. "
                    f"Last error: {self.parallel_controller.last_iteration_error}"
                )

        finally:
            # Clean up parallel processing resources
            if self.parallel_controller:
                self.parallel_controller.stop()

            # The handlers above belong to this run, so give the caller its own ones back.
            # None stands for a handler that was not installed from Python
            for signum, handler in previous_signal_handlers.items():
                if handler is not None:
                    signal.signal(signum, handler)
            self.parallel_controller = None

            # Close evolution tracer
            if self.evolution_tracer:
                self.evolution_tracer.close()
                logger.info("Evolution tracer closed")

        # Get the best program
        best_program = None
        if self.database.best_program_id:
            best_program = self.database.get(self.database.best_program_id)
            logger.info(f"Using tracked best program: {self.database.best_program_id}")

        if best_program is None:
            best_program = self.database.get_best_program()
            logger.info("Using calculated best program (tracked program not found)")

        if best_program:
            if (
                hasattr(self, "parallel_controller")
                and self.parallel_controller
                and self.parallel_controller.early_stopping_triggered
            ):
                logger.info(
                    f"🛑 Evolution complete via early stopping. Best program has metrics: "
                    f"{format_metrics_safe(best_program.metrics)}"
                )
            else:
                logger.info(
                    f"Evolution complete. Best program has metrics: "
                    f"{format_metrics_safe(best_program.metrics)}"
                )
            self._save_best_program(best_program)
            return best_program
        else:
            logger.warning("No valid programs found during evolution")
            return None

    def _log_iteration(
        self,
        iteration: int,
        parent: Program,
        child: Program,
        elapsed_time: float,
    ) -> None:
        """
        Log iteration progress

        Args:
            iteration: Iteration number
            parent: Parent program
            child: Child program
            elapsed_time: Elapsed time in seconds
        """
        # Calculate improvement using safe formatting
        improvement_str = format_improvement_safe(parent.metrics, child.metrics)

        logger.info(
            f"Iteration {iteration+1}: Child {child.id} from parent {parent.id} "
            f"in {elapsed_time:.2f}s. Metrics: "
            f"{format_metrics_safe(child.metrics)} "
            f"(Δ: {improvement_str})"
        )

    def _save_checkpoint(self, iteration: int) -> None:
        """
        Save a checkpoint

        Args:
            iteration: Current iteration number
        """
        checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Create specific checkpoint directory
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{iteration}")
        os.makedirs(checkpoint_path, exist_ok=True)

        # Save the database
        self.database.save(checkpoint_path, iteration)

        summary = self.get_pareto_summary()
        if summary is not None:
            frontier = []
            for pid in summary["frontier_ids"]:
                program = self.database.programs[pid].to_dict()
                frontier.append(
                    {
                        "id": pid,
                        "generation": program["generation"],
                        "iteration": program["iteration_found"],
                        "metrics": _frontier_metrics(program["metrics"]),
                        "island": program["metadata"].get("island"),
                    }
                )
            target = Path(checkpoint_path, "pareto_frontier.json")
            fd, tmp_name = tempfile.mkstemp(
                dir=checkpoint_path, prefix=".pareto_frontier_", suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump({**summary, "frontier": frontier}, f, indent=2, allow_nan=False)
                os.replace(tmp_name, target)
            finally:
                Path(tmp_name).unlink(missing_ok=True)

        # Save adaptive bandit scheduler state when enabled
        if self.bandit_scheduler is not None:
            bandit_state_path = os.path.join(checkpoint_path, "bandit_state.json")
            self.bandit_scheduler.save_state(bandit_state_path)
            logger.info(f"Saved adaptive bandit state to {bandit_state_path}")

        # Save the best program found so far
        best_program = None
        if self.database.best_program_id:
            best_program = self.database.get(self.database.best_program_id)
        else:
            best_program = self.database.get_best_program()

        if best_program:
            # Save the best program at this checkpoint
            best_program_path = os.path.join(checkpoint_path, f"best_program{self.file_extension}")
            with open(best_program_path, "w", encoding="utf-8") as f:
                f.write(best_program.code)

            # Save metrics
            best_program_info_path = os.path.join(checkpoint_path, "best_program_info.json")
            with open(best_program_info_path, "w") as f:
                json.dump(
                    {
                        "id": best_program.id,
                        "generation": best_program.generation,
                        "iteration": best_program.iteration_found,
                        "current_iteration": iteration,
                        # Program.to_dict() normalizes numpy metric values, so this
                        # stays JSON-serializable for Programs added outside the evaluator.
                        "metrics": best_program.to_dict()["metrics"],
                        "language": best_program.language,
                        "timestamp": best_program.timestamp,
                        "saved_at": time.time(),
                    },
                    f,
                    indent=2,
                )

            logger.info(
                f"Saved best program at checkpoint {iteration} with metrics: "
                f"{format_metrics_safe(best_program.metrics)}"
            )

        logger.info(f"Saved checkpoint at iteration {iteration} to {checkpoint_path}")

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        """Load state from a checkpoint directory"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint directory {checkpoint_path} not found")

        logger.info(f"Loading checkpoint from {checkpoint_path}")
        self.database.load(checkpoint_path)

        # Restore adaptive bandit scheduler state when present. Old checkpoints
        # without bandit_state.json load cleanly and start from the configured seed.
        if self.bandit_scheduler is not None:
            bandit_state_path = os.path.join(checkpoint_path, "bandit_state.json")
            if os.path.exists(bandit_state_path):
                try:
                    self.bandit_scheduler.load_state(bandit_state_path)
                except Exception as e:
                    raise ValueError(
                        f"Invalid checkpoint bandit state at {bandit_state_path}: {e}"
                    ) from e
                logger.info(
                    f"Loaded adaptive bandit state from {bandit_state_path} "
                    f"(updates={self.bandit_scheduler.total_updates})"
                )
            else:
                logger.info("Checkpoint has no bandit_state.json; starting adaptive ensemble fresh")

        logger.info(f"Checkpoint loaded successfully (iteration {self.database.last_iteration})")

    def get_bandit_stats(self) -> Optional[Dict[str, Any]]:
        """Return current adaptive bandit scheduler statistics, or None if disabled."""
        if self.bandit_scheduler is None:
            return None
        return self.bandit_scheduler.get_summary()

    def get_pareto_summary(self, island_idx: int | None = None) -> dict[str, Any] | None:
        """Return global or island Pareto statistics, or None when disabled."""
        return self.database.get_pareto_summary(island_idx)

    async def _run_evolution_with_checkpoints(
        self, start_iteration: int, max_iterations: int, target_score: Optional[float]
    ) -> None:
        """Run evolution with checkpoint saving support"""
        logger.info(f"Using island-based evolution with {self.config.database.num_islands} islands")
        self.database.log_island_status()

        # Run the evolution process with checkpoint callback
        await self.parallel_controller.run_evolution(
            start_iteration, max_iterations, target_score, checkpoint_callback=self._save_checkpoint
        )

        # Check if shutdown or early stopping was triggered
        if self.parallel_controller.shutdown_event.is_set():
            logger.info("Evolution stopped due to shutdown request")
            return
        elif (
            self.config.max_total_tokens is not None
            and self.parallel_controller.token_budget_exhausted
        ):
            if self.parallel_controller.completed_iterations:
                self._save_checkpoint(self.parallel_controller.last_processed_iteration)
            return
        elif self.parallel_controller.early_stopping_triggered:
            logger.info("Evolution stopped due to early stopping - saving final checkpoint")
            # Continue to save final checkpoint for early stopping

        # Save final checkpoint if needed
        # Note: start_iteration here is the evolution start (1 for fresh start, not 0)
        # max_iterations is the number of evolution iterations to run
        final_iteration = start_iteration + max_iterations - 1
        if final_iteration > 0 and final_iteration % self.config.checkpoint_interval == 0:
            self._save_checkpoint(final_iteration)

    def _save_best_program(self, program: Optional[Program] = None) -> None:
        """
        Save the best program

        Args:
            program: Best program (if None, uses the tracked best program)
        """
        # If no program is provided, use the tracked best program from the database
        if program is None:
            if self.database.best_program_id:
                program = self.database.get(self.database.best_program_id)
            else:
                # Fallback to calculating best program if no tracked best program
                program = self.database.get_best_program()

        if not program:
            logger.warning("No best program found to save")
            return

        best_dir = os.path.join(self.output_dir, "best")
        os.makedirs(best_dir, exist_ok=True)

        # Use the extension from the initial program file
        filename = f"best_program{self.file_extension}"
        code_path = os.path.join(best_dir, filename)

        with open(code_path, "w", encoding="utf-8") as f:
            f.write(program.code)

        # Save complete program info including metrics
        info_path = os.path.join(best_dir, "best_program_info.json")
        with open(info_path, "w") as f:
            json.dump(
                {
                    "id": program.id,
                    "generation": program.generation,
                    "iteration": program.iteration_found,
                    "timestamp": program.timestamp,
                    "parent_id": program.parent_id,
                    # Program.to_dict() normalizes numpy metric values, so this stays
                    # JSON-serializable for Programs added outside the evaluator.
                    "metrics": program.to_dict()["metrics"],
                    "language": program.language,
                    "saved_at": time.time(),
                },
                f,
                indent=2,
            )

        logger.info(f"Saved best program to {code_path} with program info to {info_path}")
