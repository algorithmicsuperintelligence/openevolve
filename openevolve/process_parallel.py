"""
Process-based parallel controller for true parallelism
"""

import asyncio
import heapq
import logging
import math
import multiprocessing as mp
import pickle
import random
import signal
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import suppress
from dataclasses import asdict, dataclass, fields
from numbers import Integral
from operator import itemgetter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from openevolve.config import AdaptiveEnsembleConfig, Config, validate_result_timeout
from openevolve.database import Program, ProgramDatabase
from openevolve.llm.bandit import BanditEnsembleScheduler, compute_bandit_reward
from openevolve.llm.ensemble import add_usage, take_usage
from openevolve.selection import IslandSelectionContext, IslandSelector, IslandState
from openevolve.utils.format_utils import format_metrics_safe
from openevolve.utils.metrics_utils import (
    fits_in_float,
    get_fitness_score,
    is_failed_evaluation,
    safe_numeric_average,
)

logger = logging.getLogger(__name__)

_worker_event_loop = None


def _close_worker_event_loop():
    """Release the worker's loop on orderly process exit."""
    global _worker_event_loop
    loop = _worker_event_loop
    _worker_event_loop = None
    if loop is not None and not loop.is_closed():
        try:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.run_until_complete(loop.shutdown_default_executor())
        finally:
            loop.close()
            asyncio.set_event_loop(None)


def _run_worker_async(coroutine):
    """Keep cached async clients on one loop for the lifetime of a worker."""
    global _worker_event_loop
    if _worker_event_loop is None:
        from multiprocessing.util import Finalize

        _worker_event_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(_worker_event_loop)
        Finalize(None, _close_worker_event_loop, exitpriority=10)
    return _worker_event_loop.run_until_complete(coroutine)


class _CandidateRejected(Exception):
    """Stop processing an iteration after admission rejects its child."""


@dataclass
class SerializableResult:
    """Result that can be pickled and sent between processes"""

    child_program_dict: Optional[Dict[str, Any]] = None
    parent_id: Optional[str] = None
    iteration_time: float = 0.0
    prompt: Optional[Dict[str, str]] = None
    llm_response: Optional[str] = None
    artifacts: Optional[Dict[str, Any]] = None
    iteration: int = 0
    error: Optional[str] = None
    target_island: Optional[int] = None  # Island where child should be placed
    token_usage: Optional[Dict[str, Any]] = None
    # The part of `token_usage` that each call site reports, keyed by USAGE_SOURCES
    usage_by_source: Optional[Dict[str, Dict[str, Any]]] = None
    # "diff" or "full_rewrite": the mode this iteration prompted and parsed with
    evolution_mode: Optional[str] = None
    # True when the candidate was rejected by the pre-evaluation novelty check.
    # Counted as an expected rejection (like database.add returning None), not as
    # an evaluation failure, so it must not flip produced_no_candidates.
    rejected_pre_eval: bool = False
    # Index into llm.models selected for proposal generation, and LLM call duration (s)
    llm_model_index: Optional[int] = None
    llm_latency: Optional[float] = None


EVOLUTION_MODE_DIFF = "diff"
EVOLUTION_MODE_FULL_REWRITE = "full_rewrite"

# Grace period added to the derived result budget in run_evolution (issue
# #676). Module-level so tests can patch it.
RESULT_TIMEOUT_BUFFER_S = 30


def _llm_model_result_budget(model, llm_cfg) -> float:
    """Worst-case legitimate time for one LLM call on this model.

    The retry loop in llm/openai.py makes ``retries + 1`` attempts, each
    bounded by ``timeout`` (one asyncio.wait_for around the whole SDK call,
    so SDK-internal retries consume that attempt's time), with ``retry_delay``
    between attempts. Explicit zeros are preserved.
    """
    timeout = model.timeout if model.timeout is not None else llm_cfg.timeout
    retries = model.retries if model.retries is not None else llm_cfg.retries
    delay = model.retry_delay if model.retry_delay is not None else llm_cfg.retry_delay
    timeout = float(timeout) if timeout else 0.0
    retries = int(retries) if retries else 0
    delay = float(delay) if delay else 0.0
    return (retries + 1) * timeout + retries * delay


def estimate_result_timeout(
    config: Config, num_workers: int, num_islands: int, max_iterations: int
) -> float:
    """Watchdog estimate for the submission-to-result budget of one iteration.

    A legitimate iteration can chain: one generation call (the ensemble samples
    one positive-weight model per call, so the bound is the max over models), a
    sequential LLM-judge pass when ``use_llm_feedback`` is enabled (every
    positive-weight judge is awaited in turn, falling back to the generation
    models when none are configured - mirroring LLMConfig), a second
    generation call for the novelty check when it is enabled, and the
    evaluator's own timeout. The initial batch can queue ``waves`` deep (see
    the batching in run_evolution), and the first result of a wave may have to
    wait out the previous wave.

    This is an estimate, not a promise: custom clients, embedding requests and
    multi-stage cascades are outside it. Anything past it is treated as a
    stalled worker, not a slow model. Manual mode does not use it, because a
    person can take any time to answer.
    """
    llm = config.llm
    gen_models = [m for m in llm.models if (m.weight or 0.0) > 0]
    gen_budget = max((_llm_model_result_budget(m, llm) for m in gen_models), default=0.0)

    feedback_budget = 0.0
    if config.evaluator.use_llm_feedback:
        judges = [m for m in llm.evaluator_models if (m.weight or 0.0) > 0]
        if not judges:
            judges = gen_models
        feedback_budget = sum(_llm_model_result_budget(m, llm) for m in judges)

    dbc = config.database
    novelty_enabled = bool(dbc.embedding_model) and dbc.similarity_threshold > 0.0
    novelty_budget = gen_budget if novelty_enabled else 0.0

    iteration_budget = (
        gen_budget + feedback_budget + novelty_budget + float(config.evaluator.timeout)
    )

    batch_size = min(num_workers * 2, max_iterations)
    batch_per_island = max(1, batch_size // num_islands) if batch_size > 0 else 0
    slots = min(max_iterations, batch_per_island * num_islands)
    waves = max(1, math.ceil(slots / max(1, num_workers)))
    queue_allowance = (waves - 1) * iteration_budget

    return queue_allowance + iteration_budget + RESULT_TIMEOUT_BUFFER_S


def _choose_evolution_mode(config: Config, iteration: int) -> str:
    """Pick diff or full rewrite for one iteration.

    With random_seed set, the choice is seeded from the seed and the iteration, so it does not
    depend on which worker runs the iteration and does not disturb other random draws"""
    if not config.diff_based_evolution:
        return EVOLUTION_MODE_FULL_REWRITE
    p = config.full_rewrite_probability
    if p <= 0:
        return EVOLUTION_MODE_DIFF
    if p >= 1:
        return EVOLUTION_MODE_FULL_REWRITE
    if config.random_seed is not None:
        rng = random.Random(f"{config.random_seed}:{iteration}:evolution_mode")
    else:
        rng = random.Random()
    return EVOLUTION_MODE_FULL_REWRITE if rng.random() < p else EVOLUTION_MODE_DIFF


def _prompt_template_key(evolution_mode: Optional[str]) -> str:
    """The user template an iteration in `evolution_mode` was prompted with"""
    return "full_rewrite_user" if evolution_mode == EVOLUTION_MODE_FULL_REWRITE else "diff_user"


def _worker_init(
    config_dict: dict,
    evaluation_file: str,
    parent_env: dict = None,
    log_file: Optional[str] = None,
    run_id: Optional[str] = None,
) -> None:
    """Initialize worker process with necessary components

    ``config_dict`` may arrive cloudpickle-serialized (bytes): the spawn
    start method pickles ``initargs`` with the standard pickle, which
    cannot carry custom model factories (e.g. ``init_client`` lambdas)
    that the config legitimately contains.
    """
    import os

    # Set environment from parent process
    if parent_env:
        os.environ.update(parent_env)

    if isinstance(config_dict, (bytes, bytearray)):
        # Trusted channel: the blob is produced by this same package in the
        # controller process (see start()) and travels via ProcessPoolExecutor
        # initargs - the same trust boundary as the executor's own pickling,
        # which already transports user-supplied config callables by design.
        import cloudpickle

        config_dict = cloudpickle.loads(config_dict)

    global _worker_config
    global _worker_evaluation_file
    global _worker_evaluator
    global _worker_llm_ensemble
    global _worker_prompt_sampler
    global _worker_event_loop
    global _worker_embedding_client
    global _worker_novelty_llm

    # A forked worker must not inherit a loop owned by the parent process.
    _worker_event_loop = None

    # Store config for later use
    # Reconstruct Config object from nested dictionaries
    from openevolve.config import (
        Config,
        DatabaseConfig,
        EvaluatorConfig,
        EvolutionTraceConfig,
        LLMConfig,
        LLMModelConfig,
        PromptConfig,
    )

    # Reconstruct model objects
    models = [LLMModelConfig(**m) for m in config_dict["llm"]["models"]]
    evaluator_models = [LLMModelConfig(**m) for m in config_dict["llm"]["evaluator_models"]]

    # Create LLM config with models
    llm_dict = config_dict["llm"].copy()
    llm_dict["models"] = models
    llm_dict["evaluator_models"] = evaluator_models
    adaptive_dict = llm_dict.get("adaptive_ensemble")
    if isinstance(adaptive_dict, dict):
        llm_dict["adaptive_ensemble"] = AdaptiveEnsembleConfig(**adaptive_dict)
    llm_config = LLMConfig(**llm_dict)

    # Create other configs
    prompt_config = PromptConfig(**config_dict["prompt"])
    database_dict = dict(config_dict["database"])
    # asdict() flattens the nested lexicase dataclasses; rebuild them so the
    # worker config matches the controller's typed configuration.
    lexicase_dict = database_dict.get("lexicase_selection")
    if isinstance(lexicase_dict, dict):
        from openevolve.config import LexicaseCase, LexicaseSelectionConfig

        database_dict["lexicase_selection"] = LexicaseSelectionConfig(
            **{
                **lexicase_dict,
                "cases": [LexicaseCase(**case) for case in lexicase_dict["cases"]],
            }
        )
    database_config = DatabaseConfig(**database_dict)
    evaluator_config = EvaluatorConfig(**config_dict["evaluator"])
    evolution_trace_config = EvolutionTraceConfig(**config_dict["evolution_trace"])

    _worker_config = Config(
        llm=llm_config,
        prompt=prompt_config,
        database=database_config,
        evaluator=evaluator_config,
        evolution_trace=evolution_trace_config,
        **{
            k: v
            for k, v in config_dict.items()
            if k not in ["llm", "prompt", "database", "evaluator", "evolution_trace"]
        },
    )
    _worker_evaluation_file = evaluation_file

    # These will be lazily initialized on first use
    _worker_evaluator = None
    _worker_llm_ensemble = None
    _worker_prompt_sampler = None
    _worker_embedding_client = None
    _worker_novelty_llm = None

    # A spawned worker starts with a bare logging tree (a forked one
    # inherited the controller's handlers); route worker records to the
    # owning run's log file so evaluator diagnostics are not lost. The
    # handlers mirror the controller's setup (issue #290 prefix included)
    # so both processes render records the same way.
    if log_file:
        import logging as _logging

        from openevolve.utils.logging_utils import (
            LoggerPrefixFilter,
            RunIsolationFilter,
            set_current_run_id,
        )

        if run_id:
            set_current_run_id(run_id)
        prefix_filter = None
        if config_dict.get("logger_prefix"):
            prefix_filter = LoggerPrefixFilter(config_dict["logger_prefix"])
        pkg_logger = _logging.getLogger("openevolve")
        pkg_logger.propagate = False
        pkg_logger.setLevel(
            getattr(_logging, str(config_dict.get("log_level", "INFO")).upper(), _logging.INFO)
        )
        file_handler = _logging.FileHandler(log_file)
        file_handler.setFormatter(
            _logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        if run_id:
            file_handler.addFilter(RunIsolationFilter(run_id))
        if prefix_filter is not None:
            file_handler.addFilter(prefix_filter)
        pkg_logger.addHandler(file_handler)
        console_handler = _logging.StreamHandler()
        console_format = "%(asctime)s - %(levelname)s - %(message)s"
        if prefix_filter is not None:
            # Include the (prefixed) logger name so console output is
            # distinguishable across runs as well; default format is unchanged.
            console_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            console_handler.addFilter(prefix_filter)
        console_handler.setFormatter(_logging.Formatter(console_format))
        if run_id:
            console_handler.addFilter(RunIsolationFilter(run_id))
        pkg_logger.addHandler(console_handler)


def _lazy_init_worker_components():
    """Lazily initialize expensive components on first use"""
    global _worker_evaluator
    global _worker_llm_ensemble
    global _worker_prompt_sampler

    if _worker_llm_ensemble is None:
        from openevolve.llm.ensemble import LLMEnsemble

        _worker_llm_ensemble = LLMEnsemble(_worker_config.llm.models)

    if _worker_prompt_sampler is None:
        from openevolve.prompt.sampler import PromptSampler

        _worker_prompt_sampler = PromptSampler(_worker_config.prompt)

    if _worker_evaluator is None:
        from openevolve.evaluator import Evaluator
        from openevolve.llm.ensemble import LLMEnsemble
        from openevolve.prompt.sampler import PromptSampler

        # Create evaluator-specific components
        evaluator_llm = LLMEnsemble(_worker_config.llm.evaluator_models)
        evaluator_prompt = PromptSampler(_worker_config.prompt)
        evaluator_prompt.set_templates("evaluator_system_message")

        _worker_evaluator = Evaluator(
            _worker_config.evaluator,
            _worker_evaluation_file,
            evaluator_llm,
            evaluator_prompt,
            database=None,  # No shared database in worker
            suffix=getattr(_worker_config, "file_suffix", ".py"),
            feature_dimensions=_worker_config.database.feature_dimensions,
        )


def _get_worker_novelty_components():
    """Lazily build the novelty-checking components inside a worker process.

    The controller normally runs the novelty check in ``database.add()`` after the
    evaluation has completed. To screen candidates *before* evaluation (issue #439)
    the worker needs the same embedding client and novelty LLM. The novelty LLM is
    the generation ensemble, matching the controller which sets
    ``config.database.novelty_llm = self.llm_ensemble``.
    """
    global _worker_embedding_client
    global _worker_novelty_llm

    dbc = _worker_config.database
    if not dbc.embedding_model or dbc.similarity_threshold <= 0.0:
        return None, None

    if _worker_embedding_client is None:
        from openevolve.embedding import EmbeddingClient

        _worker_embedding_client = EmbeddingClient(dbc.embedding_model, dbc.embedding_api_base)

    if _worker_novelty_llm is None:
        from openevolve.llm.ensemble import LLMEnsemble

        _worker_novelty_llm = LLMEnsemble(_worker_config.llm.models)

    return _worker_embedding_client, _worker_novelty_llm


def _precheck_novelty(
    child_code: str,
    child_id: str,
    island_idx: int,
    db_snapshot: Dict[str, Any],
    token_usage: Optional[Dict[str, Any]],
    usage_by_source: Optional[Dict[str, Dict[str, Any]]] = None,
):
    """Run the database's novelty rule before the expensive evaluation.

    Returns ``(is_novel, embedding, checked, token_usage)``. ``checked`` is False
    when novelty checking is disabled, in which case the caller evaluates normally.
    The judge's own usage is also stored in `usage_by_source["novelty"]`.
    """
    embedding_client, novelty_llm = _get_worker_novelty_components()
    if embedding_client is None:
        return True, None, False, token_usage

    from openevolve.database import Program, evaluate_novelty

    island_ids = db_snapshot["islands"][island_idx]
    known = db_snapshot["programs"]
    programs = {pid: Program(**known[pid]) for pid in island_ids if pid in known}
    candidate = Program(id=child_id, code=child_code, language=_worker_config.language)

    try:
        is_novel, embd = evaluate_novelty(
            candidate,
            programs,
            island_ids,
            embedding_client,
            _worker_config.database.similarity_threshold,
            novelty_llm,
        )
    except Exception as e:
        # Never let a novelty/embedding outage block evaluation; database.add() will
        # still run the check (and can fail the candidate there) after evaluation.
        logger.warning(f"Pre-evaluation novelty check failed, deferring to add(): {e}")
        return True, None, False, token_usage

    if novelty_llm is not None:
        from openevolve.llm.ensemble import add_usage, take_usage

        novelty_usage = take_usage(novelty_llm)
        token_usage = add_usage(token_usage, novelty_usage)
        counted = add_usage(None, novelty_usage)
        if usage_by_source is not None and counted:
            usage_by_source["novelty"] = counted

    return is_novel, embd, True, token_usage


def _run_iteration_worker(
    iteration: int, db_snapshot: Dict[str, Any], parent_id: str, inspiration_ids: List[str]
) -> SerializableResult:
    """Run a single iteration in a worker process"""
    try:
        evolution_mode = _choose_evolution_mode(_worker_config, iteration)
    except Exception as e:
        logger.exception(f"Error choosing evolution mode in worker iteration {iteration}")
        return SerializableResult(error=str(e), iteration=iteration)
    result = _run_iteration(iteration, db_snapshot, parent_id, inspiration_ids, evolution_mode)
    # Recorded on failures too, so parse/compile failure rates can be compared per mode
    result.evolution_mode = evolution_mode
    return result


def _program_rank_key_from_metrics(
    metrics: Dict[str, Any], feature_dims: Sequence[str]
) -> Tuple[int, float]:
    """Rank key matching the worker prompt ordering: valid finite evaluations first."""
    score = get_fitness_score(metrics, feature_dims)
    if not metrics or is_failed_evaluation(metrics) or not math.isfinite(score):
        return (0, score)
    return (1, score)


def _run_iteration(
    iteration: int,
    db_snapshot: Dict[str, Any],
    parent_id: str,
    inspiration_ids: List[str],
    evolution_mode: str,
) -> SerializableResult:
    """Run one iteration, prompting and parsing as `evolution_mode` says"""
    token_usage = None
    usage_by_source: Dict[str, Dict[str, Any]] = {}
    diff_based = evolution_mode == EVOLUTION_MODE_DIFF
    try:
        # Lazy initialization
        _lazy_init_worker_components()
        _worker_llm_ensemble.reseed(iteration)

        # Lazily reconstruct only the programs actually needed by this iteration
        # (parent, inspirations, and prompt context programs) instead of instantiating
        # every program in the snapshot.
        raw_programs = db_snapshot["programs"]
        reconstructed: Dict[str, Program] = {}

        def _get_program(pid: str) -> Optional[Program]:
            prog = reconstructed.get(pid)
            if prog is not None:
                return prog
            prog_dict = raw_programs.get(pid)
            if prog_dict is None:
                return None
            prog = Program(**prog_dict)
            reconstructed[pid] = prog
            return prog

        parent = _get_program(parent_id)
        if parent is None:
            raise KeyError(parent_id)
        inspirations = [prog for pid in inspiration_ids if (prog := _get_program(pid)) is not None]

        # Get parent artifacts if available
        parent_artifacts = db_snapshot["artifacts"].get(parent_id)

        # Get island-specific programs for context
        parent_island = parent.metadata.get("island", db_snapshot["current_island"])

        # Use config values for limits instead of hardcoding
        # Programs for LLM display (includes both top and diverse for inspiration)
        display_limit = (
            _worker_config.prompt.num_top_programs + _worker_config.prompt.num_diverse_programs
        )
        previous_count = _worker_config.prompt.num_previous_attempts
        if previous_count is None:
            previous_count = _worker_config.prompt.num_top_programs
        prompt_limit = max(display_limit, previous_count)

        # Rank island programs by fitness score to determine top performers for prompt context.
        # Use get_fitness_score() rather than raw combined_score or safe_numeric_average():
        # 1. NaN combined_scores map to -inf so invalid programs rank at the bottom (preventing
        #    Timsort comparison failures and incorrect promotion to LLM prompt context).
        # 2. When combined_score is absent, feature_dimensions (e.g., complexity or diversity)
        #    are excluded so high-complexity solutions do not crowd out genuinely high-performing solutions.
        # 3. Boolean flags (which subclass int in Python) are excluded from scoring.
        pre_ranked_ids = (
            db_snapshot.get("island_top_program_ids")
            if db_snapshot.get("island_top_island_id") == parent_island
            else None
        )
        if pre_ranked_ids is not None:
            top_context_programs = [
                prog
                for pid in pre_ranked_ids[:prompt_limit]
                if (prog := _get_program(pid)) is not None
            ]
        else:
            feature_dims = db_snapshot.get("feature_dimensions", [])
            island_programs = [
                prog
                for pid in db_snapshot["islands"][parent_island]
                if (prog := _get_program(pid)) is not None
            ]
            island_programs.sort(
                key=lambda prog: _program_rank_key_from_metrics(prog.metrics, feature_dims),
                reverse=True,
            )
            top_context_programs = island_programs[:prompt_limit]

        programs_for_prompt = top_context_programs[:display_limit]
        previous_programs = top_context_programs[:previous_count]

        # Build prompt
        if _worker_config.prompt.programs_as_changes_description:
            parent_changes_desc = (
                parent.changes_description or _worker_config.prompt.initial_changes_description
            )
            child_changes_desc = parent_changes_desc
        else:
            parent_changes_desc = None
            child_changes_desc = None

        prompt = _worker_prompt_sampler.build_prompt(
            current_program=parent.code,
            parent_program=parent.code,
            program_metrics=parent.metrics,
            lineage_parent_metrics=parent.metadata.get("parent_metrics"),
            previous_programs=[p.to_dict() for p in previous_programs],
            top_programs=[p.to_dict() for p in programs_for_prompt],
            inspirations=[p.to_dict() for p in inspirations],
            language=_worker_config.language,
            evolution_round=iteration,
            diff_based_evolution=diff_based,
            program_artifacts=parent_artifacts,
            feature_dimensions=db_snapshot.get("feature_dimensions", []),
            current_changes_description=parent_changes_desc,
            island_id=db_snapshot.get("sampling_island"),
        )

        iteration_start = time.time()
        llm_response = None
        selected_model_index = db_snapshot.get("selected_model_index")
        llm_latency: Optional[float] = None

        def _reject(error: str) -> SerializableResult:
            """A failed iteration that still carries what the LLM was asked and answered"""
            if token_usage and token_usage.get("finish_reason") == "length":
                error += " (response was cut off at llm.max_tokens)"
            return SerializableResult(
                error=error,
                iteration=iteration,
                token_usage=token_usage,
                usage_by_source=usage_by_source,
                prompt=prompt,
                llm_response=llm_response,
                parent_id=parent.id,
                target_island=db_snapshot.get("sampling_island"),
                llm_model_index=getattr(
                    _worker_llm_ensemble, "last_model_index", selected_model_index
                ),
                llm_latency=llm_latency,
            )

        # Generate code modification (sync wrapper for async)
        llm_start = time.monotonic()
        try:
            gen_kwargs = (
                {"model_index": selected_model_index} if selected_model_index is not None else {}
            )
            llm_response = _run_worker_async(
                _worker_llm_ensemble.generate_with_context(
                    system_message=prompt["system"],
                    messages=[{"role": "user", "content": prompt["user"]}],
                    **gen_kwargs,
                )
            )
            llm_latency = time.monotonic() - llm_start
            token_usage = getattr(_worker_llm_ensemble, "last_usage", None)
            if token_usage:
                usage_by_source["proposal"] = token_usage
        except Exception as e:
            llm_latency = time.monotonic() - llm_start
            logger.error(f"LLM generation failed: {e}")
            return _reject(error=f"LLM generation failed: {str(e)}")

        # Check for None response
        if llm_response is None:
            return _reject(error="LLM returned None response")

        # Parse response based on evolution mode
        if diff_based:
            from openevolve.utils.code_utils import (
                apply_diff_blocks,
                extract_diffs,
                format_diff_summary,
                split_diffs_by_target,
            )

            try:
                diff_blocks = extract_diffs(llm_response, _worker_config.diff_pattern)
            except ValueError as exc:
                return _reject(error=str(exc))
            if not diff_blocks:
                return _reject(error="No valid diffs found in response")

            if _worker_config.prompt.programs_as_changes_description:
                try:
                    code_blocks, desc_blocks, unmatched = split_diffs_by_target(
                        diff_blocks,
                        code_text=parent.code,
                        changes_description_text=parent_changes_desc,
                    )
                except Exception as e:
                    return _reject(error=str(e))

                child_code, _ = apply_diff_blocks(parent.code, code_blocks)
                child_changes_desc, desc_applied = apply_diff_blocks(
                    parent_changes_desc, desc_blocks
                )

                # Must update the previous changes description
                if (
                    desc_applied == 0
                    or not child_changes_desc.strip()
                    or child_changes_desc.strip() == parent_changes_desc.strip()
                ):
                    return _reject(
                        error="changes_description was not updated or empty, program is discarded"
                    )

                # The new description must not claim a code change that was not made
                if child_code == parent.code:
                    error = "Diff did not change the parent program"
                    if unmatched:
                        error += (
                            f" ({len(unmatched)} of {len(diff_blocks)} SEARCH block(s) matched "
                            "neither the program nor its changes_description)"
                        )
                    return _reject(error=error)
                if unmatched:
                    logger.warning(
                        f"Iteration {iteration}: {len(unmatched)} of {len(diff_blocks)} SEARCH "
                        "block(s) matched neither the parent program nor its changes_description"
                    )

                changes_summary = format_diff_summary(
                    code_blocks,
                    max_line_len=_worker_config.prompt.diff_summary_max_line_len,
                    max_lines=_worker_config.prompt.diff_summary_max_lines,
                )
            else:
                # All diffs applied only to code
                child_code, applied = apply_diff_blocks(parent.code, diff_blocks)
                if applied == 0:
                    return _reject(
                        error=(
                            f"None of the {len(diff_blocks)} SEARCH block(s) matched the "
                            "parent program"
                        ),
                    )
                if applied < len(diff_blocks):
                    logger.warning(
                        f"Iteration {iteration}: only {applied} of {len(diff_blocks)} "
                        "SEARCH block(s) matched the parent program"
                    )
                if child_code == parent.code:
                    return _reject(error="Diff did not change the parent program")
                changes_summary = format_diff_summary(
                    diff_blocks,
                    max_line_len=_worker_config.prompt.diff_summary_max_line_len,
                    max_lines=_worker_config.prompt.diff_summary_max_lines,
                )
        else:
            from openevolve.utils.code_utils import parse_full_rewrite

            new_code = parse_full_rewrite(llm_response, _worker_config.language)
            if not new_code:
                return _reject(error=f"No valid code found in response")

            # The parsed rewrite has no newline at its end, but most program files do
            if new_code.strip() == parent.code.strip():
                return _reject(error="Rewrite is identical to the parent program")

            child_code = new_code
            changes_summary = "Full rewrite"

        # Revert edits made outside the EVOLVE-BLOCK regions if configured
        if _worker_config.enforce_evolve_blocks:
            from openevolve.utils.code_utils import enforce_evolve_blocks

            try:
                enforced_code = enforce_evolve_blocks(parent.code, child_code)
            except ValueError as exc:
                return _reject(error=str(exc))
            if enforced_code != child_code:
                logger.info(
                    f"Iteration {iteration}: reverted edits outside the EVOLVE-BLOCK regions"
                )
                child_code = enforced_code
                if child_code == parent.code:
                    return _reject(error="All edits were outside the EVOLVE-BLOCK regions")

        # Check code length
        if len(child_code) > _worker_config.max_code_length:
            return _reject(
                error=f"Generated code exceeds maximum length ({len(child_code)} > {_worker_config.max_code_length})"
            )

        # Evaluate the child program
        import uuid

        child_id = str(uuid.uuid4())

        # Novelty pre-check (issue #439): reject clearly non-novel candidates before
        # paying for their evaluation. database.add() runs the same rule afterwards,
        # but by then the expensive evaluation has already happened. Compare against
        # the island the child will be admitted to (the explicit target island), not
        # the parent's island, to match add(target_island=...).
        precheck_island = db_snapshot.get("sampling_island")
        if precheck_island is None:
            precheck_island = parent_island
        is_novel, novelty_embedding, novelty_checked, token_usage = _precheck_novelty(
            child_code, child_id, precheck_island, db_snapshot, token_usage, usage_by_source
        )
        if not is_novel:
            rejected = _reject(error="Candidate rejected by pre-evaluation novelty check")
            rejected.rejected_pre_eval = True
            return rejected

        try:
            child_metrics = _run_worker_async(
                _worker_evaluator.evaluate_program(child_code, child_id)
            )
        finally:
            # Attribute feedback to this iteration even if evaluation raises.
            evaluator_usage = take_usage(getattr(_worker_evaluator, "llm_ensemble", None))
            token_usage = add_usage(token_usage, evaluator_usage)
            counted = add_usage(None, evaluator_usage)
            if counted:
                usage_by_source["evaluator"] = counted

        # Get artifacts
        artifacts = _worker_evaluator.get_pending_artifacts(child_id)

        # Create child program
        child_metadata = {
            "changes": changes_summary,
            "parent_metrics": parent.metrics,
            "island": parent_island,
            "token_usage": token_usage,
            "evolution_mode": evolution_mode,
            "llm_model": getattr(_worker_llm_ensemble, "last_model", None),
        }
        if novelty_checked:
            # Signals database.add() that the novelty rule already ran pre-evaluation.
            child_metadata["_novelty_prechecked"] = True

        child_program = Program(
            id=child_id,
            code=child_code,
            changes_description=child_changes_desc,
            language=_worker_config.language,
            parent_id=parent.id,
            generation=parent.generation + 1,
            metrics=child_metrics,
            iteration_found=iteration,
            metadata=child_metadata,
            embedding=novelty_embedding,
        )

        iteration_time = time.time() - iteration_start

        # Get target island from snapshot (where child should be placed)
        target_island = db_snapshot.get("sampling_island")

        return SerializableResult(
            child_program_dict=child_program.to_dict(),
            parent_id=parent.id,
            iteration_time=iteration_time,
            prompt=prompt,
            llm_response=llm_response,
            artifacts=artifacts,
            iteration=iteration,
            target_island=target_island,
            token_usage=token_usage,
            usage_by_source=usage_by_source,
            llm_model_index=getattr(_worker_llm_ensemble, "last_model_index", selected_model_index),
            llm_latency=llm_latency,
        )

    except Exception as e:
        logger.exception(f"Error in worker iteration {iteration}")
        return SerializableResult(
            error=str(e),
            iteration=iteration,
            token_usage=token_usage,
            usage_by_source=usage_by_source,
        )


def _wait_for_processes(processes: tuple[mp.Process, ...], timeout: float) -> list[mp.Process]:
    """Wait for process handles to observe worker exits without blocking indefinitely."""
    deadline = time.monotonic() + timeout
    alive = list(processes)
    while alive:
        next_alive = []
        for process in alive:
            try:
                process.join(timeout=0)
                if process.is_alive():
                    next_alive.append(process)
            except (AssertionError, ValueError):
                continue
        alive = next_alive
        remaining = deadline - time.monotonic()
        if not alive or remaining <= 0:
            break
        time.sleep(min(0.001, remaining))
    return alive


def _terminate_process_pool(executor: ProcessPoolExecutor, with_children: bool = False) -> None:
    """Cancel queued work and ensure all process-pool workers have exited."""
    # Python < 3.14 has no public force-shutdown API. Capture only this
    # executor's workers before shutdown clears its private process mapping.
    process_map = getattr(executor, "_processes", None) or {}
    processes = tuple(process_map.copy().values())
    terminate_workers = getattr(executor, "terminate_workers", None)

    if with_children:
        import psutil

        from openevolve.evaluation_process import end_processes

        # Before the rest, or the pool replaces a worker that ends in the meantime
        executor.shutdown(wait=False, cancel_futures=True)
        workers = []
        for process in processes:
            with suppress(psutil.NoSuchProcess):
                if process.is_alive():
                    workers.append(psutil.Process(process.pid))
        end_processes(*workers)

    if callable(terminate_workers):
        terminate_workers()
    else:
        executor.shutdown(wait=False, cancel_futures=True)
        for process in processes:
            try:
                if process.is_alive():
                    process.terminate()
            except (ProcessLookupError, ValueError):
                continue

    surviving_processes = _wait_for_processes(processes, timeout=1.0)
    for process in surviving_processes:
        try:
            process.kill()
        except (ProcessLookupError, ValueError):
            continue

    surviving_processes = _wait_for_processes(tuple(surviving_processes), timeout=1.0)
    if surviving_processes:
        logger.warning(
            "Process-pool workers did not exit: %s",
            [process.pid for process in surviving_processes],
        )


def _is_failed_program_metrics(metrics: Dict[str, Any]) -> bool:
    """Return True when child program metrics represent a failed or timed-out evaluation."""
    if metrics.get("error") is not None or bool(metrics.get("timeout")):
        return True
    return is_failed_evaluation(metrics)


def meets_target_score(metrics: Dict[str, Any], target_score: Optional[float]) -> bool:
    """Only a finite combined score from a successful evaluation can satisfy the target."""
    if target_score is None or not metrics or _is_failed_program_metrics(metrics):
        return False
    score = metrics.get("combined_score")
    return (
        isinstance(score, (int, float))
        and not isinstance(score, bool)
        # An int can be too large for float(), but it still compares exactly.
        and abs(score) < math.inf
        and score >= target_score
    )


def _executor_kwargs(num_workers: int, max_tasks_per_child: Optional[int]) -> Dict[str, Any]:
    """Build the ProcessPoolExecutor kwargs for the evaluation pool.

    On Linux the pool uses the spawn start method. CPython's default there
    is fork for 3.10 through 3.13 (3.14 changed the default to forkserver),
    and fork makes each worker inherit the controller's already-imported
    native thread pools; an evaluator that touches one (polars, some
    BLAS/threading configurations, tokenizers, ...) blocks forever inside
    its first call. The evaluation timeout cannot stop the running call
    (issue #610): the candidate is marked timed out while the blocked call
    survives in the worker. spawn gives every worker a clean interpreter,
    matching what macOS and Windows already use. When
    ``max_tasks_per_child`` is set on Python >= 3.11 it is passed through
    (CPython then also uses spawn unless a context is supplied).
    """
    import sys

    kwargs: Dict[str, Any] = {
        "max_workers": num_workers,
    }
    if sys.version_info >= (3, 11):
        kwargs["max_tasks_per_child"] = max_tasks_per_child
    elif max_tasks_per_child is not None:
        logger.warning(
            "max_tasks_per_child is only supported in Python 3.11+. "
            "Ignoring max_tasks_per_child and using spawn start method."
        )
        kwargs["mp_context"] = mp.get_context("spawn")
    if sys.platform.startswith("linux"):
        kwargs["mp_context"] = mp.get_context("spawn")
    return kwargs


class ProcessParallelController:
    """Controller for process-based parallel evolution"""

    def __init__(
        self,
        config: Config,
        evaluation_file: str,
        database: ProgramDatabase,
        evolution_tracer=None,
        file_suffix: str = ".py",
        island_selector: Optional[IslandSelector] = None,
        log_file: Optional[str] = None,
        run_id: Optional[str] = None,
        bandit_scheduler: Optional[BanditEnsembleScheduler] = None,
    ):
        self.config = config
        self.evaluation_file = evaluation_file
        self.database = database
        self.evolution_tracer = evolution_tracer
        self.file_suffix = file_suffix
        self.island_selector = island_selector
        self.log_file = log_file
        self.run_id = run_id

        if bandit_scheduler is not None:
            self.bandit_scheduler: Optional[BanditEnsembleScheduler] = bandit_scheduler
        elif (
            config.llm.adaptive_ensemble is not None
            and config.llm.adaptive_ensemble.is_enabled
            and config.llm.models
        ):
            fallback_seed = (
                config.llm.models[0].random_seed
                if config.llm.models[0].random_seed is not None
                else (
                    config.llm.random_seed
                    if config.llm.random_seed is not None
                    else config.random_seed
                )
            )
            self.bandit_scheduler = BanditEnsembleScheduler(
                config.llm.models,
                config.llm.adaptive_ensemble,
                fallback_seed=fallback_seed,
            )
        else:
            self.bandit_scheduler = None
        # Maps in-flight iteration -> (selected_model_index, parent_fitness_score)
        self._pending_bandit_info: Dict[int, Tuple[int, Optional[float]]] = {}

        self.executor: Optional[ProcessPoolExecutor] = None
        # Not mp.Event(): its set() in a signal handler waits forever for an interrupted is_set()
        self.shutdown_event = threading.Event()
        self.early_stopping_triggered = False

        # Per-run outcome counters, reset by run_evolution (issue #288)
        self.token_budget_exhausted = False
        self.last_processed_iteration = 0
        self.completed_iterations = 0
        self.successful_iterations = 0
        self.length_rejected_iterations = 0
        self.pre_eval_rejected_iterations = 0
        self.last_iteration_error: Optional[str] = None
        # True when the last run completed iterations but every one of them failed
        # before producing a candidate program
        self.produced_no_candidates = False

        # Number of worker processes
        self.num_workers = config.evaluator.parallel_evaluations
        self.num_islands = config.database.num_islands

        logger.info(f"Initialized process parallel controller with {self.num_workers} workers")

    def _serialize_config(self, config: Config) -> dict:
        """Serialize config object to a dictionary that can be pickled"""
        # Manual serialization to handle nested objects properly

        # The asdict() call itself triggers deepcopy, which cannot serialize a live novelty_llm
        # client. Clear it temporarily during serialization without mutating caller state.
        saved_novelty_llm = config.database.novelty_llm
        config.database.novelty_llm = None
        try:
            # Forward every remaining top-level field automatically. Listing them by hand
            # let new fields fall back to their defaults in workers (issue #516)
            nested_sections = {"llm", "prompt", "database", "evaluator", "evolution_trace"}
            top_level = {
                f.name: getattr(config, f.name)
                for f in fields(Config)
                if f.name not in nested_sections
            }

            return {
                "llm": {
                    "models": [asdict(m) for m in config.llm.models],
                    "evaluator_models": [asdict(m) for m in config.llm.evaluator_models],
                    "api_base": config.llm.api_base,
                    "api_key": config.llm.api_key,
                    "temperature": config.llm.temperature,
                    "top_p": config.llm.top_p,
                    "max_tokens": config.llm.max_tokens,
                    "timeout": config.llm.timeout,
                    "retries": config.llm.retries,
                    "retry_delay": config.llm.retry_delay,
                    "adaptive_ensemble": (
                        asdict(config.llm.adaptive_ensemble)
                        if config.llm.adaptive_ensemble is not None
                        else None
                    ),
                },
                "prompt": asdict(config.prompt),
                "database": asdict(config.database),
                "evaluator": asdict(config.evaluator),
                "evolution_trace": asdict(config.evolution_trace),
                **top_level,
                "file_suffix": self.file_suffix,
            }
        finally:
            config.database.novelty_llm = saved_novelty_llm

    def start(self) -> None:
        """Start the process pool"""
        # Convert config to dict for pickling
        # We need to be careful with nested dataclasses
        config_dict = self._serialize_config(self.config)

        # Pass current environment to worker processes
        import os

        current_env = dict(os.environ)

        # cloudpickle the config: the spawn start method pickles initargs
        # with the standard pickle, which cannot carry custom model
        # factories (e.g. init_client lambdas) that the config may contain.
        import cloudpickle

        config_blob = cloudpickle.dumps(config_dict)

        executor_kwargs = _executor_kwargs(self.num_workers, self.config.max_tasks_per_child)
        executor_kwargs["initializer"] = _worker_init
        executor_kwargs["initargs"] = (
            config_blob,
            self.evaluation_file,
            current_env,
            self.log_file,
            self.run_id,
        )

        # Create process pool with initializer
        self.executor = ProcessPoolExecutor(**executor_kwargs)
        logger.info(f"Started process pool with {self.num_workers} workers")

    def stop(self) -> None:
        """Stop the process pool"""
        self.shutdown_event.set()

        executor = self.executor
        self.executor = None
        if executor:
            isolated = self.config.evaluator.isolation == "process"
            _terminate_process_pool(executor, with_children=isolated)

        logger.info("Stopped process pool")

    def request_shutdown(self) -> None:
        """Request graceful shutdown"""
        logger.info("Graceful shutdown requested...")
        self.shutdown_event.set()

    def _create_database_snapshot(
        self,
        parent_id: Optional[str] = None,
        *,
        inspiration_ids: Optional[Sequence[str]] = None,
        target_island: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Create a serializable snapshot of the database state.

        When ``inspiration_ids`` and ``target_island`` are supplied (the worker
        submission path), builds a minimal scoped snapshot containing only the
        programs the worker actually reads: the parent, the sampled inspirations,
        and the top prompt-context programs from the parent's island (plus the
        pre-check island's programs only when pre-evaluation novelty checking is
        enabled). This reduces per-iteration serialization and IPC from O(N) to
        O(I log K + K) where K is the prompt display limit.

        When called without ``inspiration_ids`` and ``target_island`` (legacy or
        diagnostic callers), preserves the full snapshot including up to
        ``max_snapshot_artifacts`` artifacts with ``parent_id`` first.

        Args:
            parent_id: The parent the worker will mutate. Its artifacts are always
                included (within max_snapshot_artifacts), because the worker puts them
                in the prompt.
            inspiration_ids: Sampled inspiration program IDs for this iteration.
            target_island: Island receiving the child candidate.
        """
        feature_dims = self.database.config.feature_dimensions
        max_artifacts = self.database.config.max_snapshot_artifacts
        programs_map = self.database.programs

        if inspiration_ids is not None and target_island is not None:
            parent = programs_map.get(parent_id) if parent_id is not None else None
            parent_island = (
                parent.metadata.get("island", self.database.current_island)
                if parent is not None
                else target_island
            )
            prompt_cfg = self.config.prompt
            display_limit = prompt_cfg.num_top_programs + prompt_cfg.num_diverse_programs
            previous_count = (
                prompt_cfg.num_previous_attempts
                if prompt_cfg.num_previous_attempts is not None
                else prompt_cfg.num_top_programs
            )
            prompt_limit = max(0, display_limit, previous_count)

            top_ids: List[str] = []
            num_islands = len(self.database.islands)
            if prompt_limit > 0 and 0 <= parent_island < num_islands:
                island_ids = self.database.islands[parent_island]
                if len(island_ids) <= prompt_limit:
                    top_ids = [pid for pid in island_ids if pid in programs_map]
                    top_ids.sort(
                        key=lambda pid: _program_rank_key_from_metrics(
                            programs_map[pid].metrics, feature_dims
                        ),
                        reverse=True,
                    )
                else:
                    ranked = (
                        (_program_rank_key_from_metrics(prog.metrics, feature_dims), pid)
                        for pid in island_ids
                        if (prog := programs_map.get(pid)) is not None
                    )
                    top_ids = [
                        pid for _, pid in heapq.nlargest(prompt_limit, ranked, key=itemgetter(0))
                    ]

            needed_ids = set(top_ids)
            if parent_id is not None and parent_id in programs_map:
                needed_ids.add(parent_id)
            for insp_id in inspiration_ids:
                if insp_id in programs_map:
                    needed_ids.add(insp_id)

            dbc = self.config.database
            novelty_enabled = bool(dbc.embedding_model) and dbc.similarity_threshold > 0.0
            if novelty_enabled and num_islands > 0:
                precheck_island = target_island % num_islands
                precheck_ids = [
                    pid for pid in self.database.islands[precheck_island] if pid in programs_map
                ]
                needed_ids.update(precheck_ids)
                islands_snapshot: List[List[str]] = [[] for _ in range(num_islands)]
                islands_snapshot[precheck_island] = precheck_ids
            else:
                islands_snapshot = [[] for _ in range(num_islands)]

            artifacts_snapshot: Dict[str, Any] = {}
            if (max_artifacts is None or max_artifacts > 0) and parent_id is not None:
                parent_artifacts = self.database.get_artifacts(parent_id)
                if parent_artifacts:
                    artifacts_snapshot[parent_id] = parent_artifacts

            return {
                "programs": {pid: programs_map[pid].to_dict() for pid in needed_ids},
                "islands": islands_snapshot,
                "current_island": self.database.current_island,
                "feature_dimensions": feature_dims,
                "artifacts": artifacts_snapshot,
                "island_top_island_id": parent_island,
                "island_top_program_ids": top_ids,
            }

        # Unscoped full-snapshot path (backward compatibility for direct callers)
        snapshot = {
            "programs": {pid: prog.to_dict() for pid, prog in programs_map.items()},
            "islands": [list(island) for island in self.database.islands],
            "current_island": self.database.current_island,
            "feature_dimensions": feature_dims,
            "artifacts": {},  # Will be populated selectively
        }

        # Include artifacts (execution outputs/errors) for a limited number of programs.
        # This does NOT affect program code - all programs are fully serialized above.
        # With max_artifact_bytes=20KB and population_size=1000, artifacts could be 20MB total,
        # which would significantly slow worker process initialization. The default limit of 100
        # keeps artifact data under 2MB.
        # Configure via database.max_snapshot_artifacts (None for unlimited).
        program_ids = list(programs_map.keys())
        # The worker reads only the parent's artifacts. Put the parent first so the limit
        # cannot cut it off once the database holds more programs than the limit.
        if parent_id in programs_map:
            program_ids.remove(parent_id)
            program_ids.insert(0, parent_id)
        if max_artifacts is not None:
            program_ids = program_ids[:max_artifacts]
        for pid in program_ids:
            artifacts = self.database.get_artifacts(pid)
            if artifacts:
                snapshot["artifacts"][pid] = artifacts

        return snapshot

    def _select_island(self, iteration: int, island_pending: Dict[int, List[int]]) -> int:
        """Ask a custom policy for an island using a read-only state snapshot."""
        # A checkpoint can retain more islands than this run schedules. Keep
        # the selector's stats aligned with pending_counts and the valid IDs.
        stats = self.database.get_island_stats()[: self.num_islands]
        context = IslandSelectionContext(
            iteration=iteration,
            pending_counts=tuple(len(island_pending[i]) for i in range(self.num_islands)),
            islands=tuple(
                IslandState(
                    population_size=stat["population_size"],
                    best_score=stat["best_score"],
                    average_score=stat["average_score"],
                    diversity=stat["diversity"],
                    generation=stat["generation"],
                )
                for stat in stats
            ),
        )
        island_id = self.island_selector(context)
        if (
            isinstance(island_id, bool)
            or not isinstance(island_id, Integral)
            or not 0 <= island_id < self.num_islands
        ):
            raise ValueError(
                f"island_selector must return an integer island ID in [0, {self.num_islands - 1}], "
                f"got {island_id!r}"
            )
        return int(island_id)

    def _checkpoint_if_due(self, iteration: int, callback=None, is_new_best: bool = False) -> None:
        # Save the complete drained state once, even if the results arrive out of order.
        if self.token_budget_exhausted:
            return
        # Don't checkpoint at iteration 0 (that's just the initial program)
        if iteration <= 0:
            return
        interval_hit = iteration % self.config.checkpoint_interval == 0
        improvement_hit = self.config.checkpoint_on_improvement and is_new_best
        if not (interval_hit or improvement_hit):
            return
        if interval_hit:
            logger.info("Checkpoint interval reached at iteration %d", iteration)
        else:
            logger.info("Checkpointing new best solution at iteration %d", iteration)
        self.database.log_island_status()
        if self.bandit_scheduler is not None:
            logger.info(self.bandit_scheduler.format_status())
        if callback:
            callback(iteration)

    def get_bandit_stats(self) -> Optional[Dict[str, Any]]:
        """Return current adaptive bandit statistics, or None when disabled."""
        if self.bandit_scheduler is None:
            return None
        return self.bandit_scheduler.get_summary()

    async def run_evolution(
        self,
        start_iteration: int,
        max_iterations: int,
        target_score: Optional[float] = None,
        checkpoint_callback=None,
    ):
        """Run evolution with process-based parallelism"""
        if not self.executor:
            raise RuntimeError("Process pool not started")

        self.config.validate_token_budget()
        limit = self.config.max_total_tokens
        usage = self.database.token_usage
        usage_by_source = self.database.token_usage_by_source
        self.last_processed_iteration = start_iteration - 1
        self._pending_bandit_info = {}
        self.token_budget_exhausted = limit is not None and usage["total_tokens"] >= limit
        if limit is not None:
            if self.database.legacy_token_usage:
                logger.warning("Checkpoint has no historical token usage. Counting from zero.")
            logger.info("Token budget: %d of %d used", usage["total_tokens"], limit)

        total_iterations = start_iteration + max_iterations

        logger.info(
            f"Starting process-based evolution from iteration {start_iteration} "
            f"for {max_iterations} iterations (total: {total_iterations})"
        )

        # Track pending futures by island to maintain distribution
        pending_futures: Dict[int, Future] = {}
        # Result deadline (submission time + result budget) per pending
        # iteration, enforced by the polling loop (issue #676).
        future_deadlines: Dict[int, float] = {}
        island_pending: Dict[int, List[int]] = {i: [] for i in range(self.num_islands)}
        batch_size = min(self.num_workers * 2, max_iterations)
        batch_per_island = max(1, batch_size // self.num_islands) if batch_size > 0 else 0

        # Frozen for the whole run so logging stays consistent even if the
        # config object is mutated mid-run.
        if self.config.evaluator.result_timeout is not None:
            # Re-validate at use: the config is mutable after construction,
            # and a non-finite deadline would restore the original hang.
            result_timeout_seconds = validate_result_timeout(self.config.evaluator.result_timeout)
            result_timeout_source = "evaluator.result_timeout override"
        elif self.config.llm.manual_mode:
            # A person answers each LLM call, so there is no time after which
            # an iteration must be stuck.
            result_timeout_seconds = math.inf
            result_timeout_source = "manual mode"
        else:
            result_timeout_seconds = estimate_result_timeout(
                self.config, self.num_workers, self.num_islands, max_iterations
            )
            if not math.isfinite(result_timeout_seconds):
                raise ValueError(
                    "derived result deadline is not finite; check evaluator.timeout "
                    "and the llm timeout/retry settings"
                )
            result_timeout_source = "derived watchdog estimate"
        if math.isinf(result_timeout_seconds):
            logger.info(f"Result deadline: none ({result_timeout_source})")
        else:
            logger.info(
                f"Result deadline: {result_timeout_seconds:g}s per iteration "
                f"({result_timeout_source})"
            )

        def _register(future: Optional[Future], iteration: int, island_id: int) -> None:
            if future is None:
                return
            pending_futures[iteration] = future
            island_pending[island_id].append(iteration)
            future_deadlines[iteration] = time.monotonic() + result_timeout_seconds

        # Submit initial batch - distribute across islands
        current_iteration = start_iteration

        if self.token_budget_exhausted:
            logger.info("Token budget already exhausted. No iterations submitted.")
        elif self.island_selector is None:
            # Preserve the original round-robin distribution by default.
            for island_id in range(self.num_islands):
                for _ in range(batch_per_island):
                    if current_iteration < total_iterations:
                        future = self._submit_iteration(current_iteration, island_id)
                        _register(future, current_iteration, island_id)
                        current_iteration += 1
        else:
            # Keep the original initial batch size, but let the policy place each task.
            initial_slots = min(max_iterations, batch_per_island * self.num_islands)
            for _ in range(initial_slots):
                island_id = self._select_island(current_iteration, island_pending)
                future = self._submit_iteration(current_iteration, island_id)
                _register(future, current_iteration, island_id)
                current_iteration += 1

        next_iteration = current_iteration
        completed_iterations = 0
        # Iterations whose worker produced a candidate program. A run where this
        # stays at zero (e.g. the LLM endpoint is down) made no progress at all.
        successful_iterations = 0
        length_rejected_iterations = 0
        pre_eval_rejected_iterations = 0
        self.length_rejected_iterations = 0
        self.last_iteration_error = None
        missing_usage = 0

        def record_usage(reported, source=None):
            """Add `reported` to the run total, or to one source's counters when given"""
            target = usage if source is None else usage_by_source.get(source)
            if not isinstance(reported, dict) or not reported or target is None:
                return
            for key in usage:
                count = reported.get(key, 1 if key == "calls" else 0)
                if type(count) is int and count >= 0:
                    target[key] += count
            if (
                limit is not None
                and not self.token_budget_exhausted
                and usage["total_tokens"] >= limit
            ):
                self.token_budget_exhausted = True
                logger.info(
                    "Token budget reached (%d/%d). Draining %d outstanding iterations.",
                    usage["total_tokens"],
                    limit,
                    len(pending_futures),
                )

        def record_novelty_usage():
            # Both new children and migrating copies can trigger the judge in this process.
            novelty_usage = take_usage(getattr(self.database, "novelty_llm", None))
            record_usage(novelty_usage)
            record_usage(novelty_usage, "novelty")

        # Early stopping tracking
        early_stopping_enabled = self.config.early_stopping_patience is not None
        if early_stopping_enabled:
            best_score = float("-inf")
            iterations_without_improvement = 0
            if self.config.early_stopping_patience <= 0:
                logger.info(
                    f"Early stopping patience is set to a non-positive value, running event-based early-stopping, "
                    f"Early stop when metric '{self.config.early_stopping_metric}' reaches {self.config.convergence_threshold}"
                )
            else:
                logger.info(
                    f"Early stopping enabled: patience={self.config.early_stopping_patience}, "
                    f"threshold={self.config.convergence_threshold}, "
                    f"metric={self.config.early_stopping_metric}"
                )
        else:
            logger.info("Early stopping disabled")

        # Process results as they complete
        while (
            pending_futures
            and completed_iterations < max_iterations
            and not self.shutdown_event.is_set()
        ):
            # Find the first actionable future in submission order: a completed
            # one wins, otherwise a pending one past its result deadline (#676).
            # Checking deadlines on every pass keeps an overdue future from
            # being starved indefinitely by a stream of newer completions.
            now = time.monotonic()
            completed_iteration = None
            result_timed_out = False
            for iteration, pending_future in pending_futures.items():
                if pending_future.done():
                    completed_iteration = iteration
                    break
                if now >= future_deadlines[iteration]:
                    completed_iteration = iteration
                    result_timed_out = True
                    break

            if completed_iteration is None:
                await asyncio.sleep(0.01)
                continue

            # Process completed (or expired) result
            self.last_processed_iteration = max(self.last_processed_iteration, completed_iteration)
            future = pending_futures.pop(completed_iteration)
            future_deadlines.pop(completed_iteration, None)
            bandit_info = self._pending_bandit_info.pop(completed_iteration, None)
            bandit_updated = False
            bandit_reward: Optional[float] = None
            checkpoint_checked = False

            def _record_bandit(
                *,
                valid: bool,
                child_score: Optional[float] = None,
                total_tokens: Optional[int] = None,
                latency_seconds: Optional[float] = None,
                _info: Optional[Tuple[int, Optional[float]]] = bandit_info,
                _iter: int = completed_iteration,
            ) -> Optional[float]:
                nonlocal bandit_updated, bandit_reward
                if self.bandit_scheduler is None or _info is None or bandit_updated:
                    return bandit_reward
                arm_idx, parent_score = _info
                reward = compute_bandit_reward(
                    valid=valid,
                    parent_score=parent_score,
                    child_score=child_score,
                    config=self.bandit_scheduler.config,
                    total_tokens=total_tokens,
                    latency_seconds=latency_seconds,
                )
                bandit_reward = self.bandit_scheduler.update(arm_idx, reward)
                bandit_updated = True
                logger.debug(
                    "Adaptive ensemble update (iter=%d, arm=%d/%s, valid=%s, reward=%.4f)",
                    _iter,
                    arm_idx,
                    self.bandit_scheduler.model_names[arm_idx],
                    valid,
                    bandit_reward,
                )
                return bandit_reward

            reported_total = None
            try:
                # Enforce the frozen result deadline (issue #676)
                timeout_seconds = result_timeout_seconds
                if result_timed_out:
                    # The result deadline passed while the worker was still
                    # running (#676): route through the timeout handler so the
                    # iteration is accounted, the failure is traced, and a
                    # replacement can be submitted. future.cancel() cannot stop
                    # a running worker; it only releases controller-side
                    # tracking.
                    raise FutureTimeoutError()
                result = future.result(timeout=timeout_seconds)

                record_usage(result.token_usage)
                for source, part in (result.usage_by_source or {}).items():
                    record_usage(part, source)
                token_str = ""
                if isinstance(result.token_usage, dict):
                    reported_total = result.token_usage.get("total_tokens")
                    pt = result.token_usage.get("prompt_tokens", 0)
                    ct = result.token_usage.get("completion_tokens", 0)
                    tt = result.token_usage.get("total_tokens", 0)
                    token_str = f" | tokens: {tt} (prompt: {pt}, completion: {ct})"

                proposal_usage = (
                    result.usage_by_source.get("proposal")
                    if isinstance(result.usage_by_source, dict)
                    else None
                )
                if not isinstance(proposal_usage, dict):
                    proposal_usage = (
                        result.token_usage if isinstance(result.token_usage, dict) else None
                    )
                proposal_tokens = (
                    proposal_usage.get("total_tokens") if isinstance(proposal_usage, dict) else None
                )
                proposal_latency = (
                    result.llm_latency
                    if getattr(result, "llm_latency", None) is not None
                    else result.iteration_time
                )

                pre_rejected = getattr(result, "rejected_pre_eval", False)
                if result.error and not pre_rejected:
                    _record_bandit(
                        valid=False,
                        total_tokens=proposal_tokens,
                        latency_seconds=proposal_latency,
                    )
                    self.last_iteration_error = result.error
                    if result.error.startswith("Generated code exceeds maximum length"):
                        length_rejected_iterations += 1
                    mode_str = f" [{result.evolution_mode}]" if result.evolution_mode else ""
                    logger.warning(
                        f"Iteration {completed_iteration} error{mode_str}: "
                        f"{result.error}{token_str}"
                    )
                    if self.evolution_tracer:
                        self.evolution_tracer.log_failure(
                            iteration=completed_iteration,
                            error=result.error,
                            parent_id=result.parent_id,
                            evolution_mode=result.evolution_mode,
                            prompt=result.prompt,
                            llm_response=result.llm_response,
                            token_usage=result.token_usage,
                            island_id=result.target_island,
                        )
                elif pre_rejected:
                    _record_bandit(
                        valid=False,
                        total_tokens=proposal_tokens,
                        latency_seconds=proposal_latency,
                    )
                    # Expected outcome of the pre-evaluation novelty check: the
                    # candidate was generated but not novel enough to evaluate.
                    pre_eval_rejected_iterations += 1
                    mode_str = f" [{result.evolution_mode}]" if result.evolution_mode else ""
                    logger.info(
                        f"Iteration {completed_iteration}: rejected before evaluation "
                        f"(novelty){mode_str}{token_str}"
                    )
                elif result.child_program_dict:
                    successful_iterations += 1

                    # Reconstruct program from dict
                    child_program = Program(**result.child_program_dict)

                    # Add to database with explicit target_island to ensure proper island placement
                    # This fixes issue #391: children should go to the target island, not inherit
                    # from the parent (which may be from a different island due to fallback sampling)
                    try:
                        admitted_id = self.database.add(
                            child_program,
                            iteration=completed_iteration,
                            target_island=result.target_island,
                        )
                    finally:
                        record_novelty_usage()
                    if admitted_id is None:
                        raise _CandidateRejected(child_program.id)

                    eval_failed = _is_failed_program_metrics(child_program.metrics)
                    child_score = (
                        None
                        if eval_failed
                        else get_fitness_score(
                            child_program.metrics,
                            self.config.database.feature_dimensions,
                        )
                    )
                    _record_bandit(
                        valid=not eval_failed,
                        child_score=child_score,
                        total_tokens=proposal_tokens,
                        latency_seconds=proposal_latency,
                    )

                    # Store artifacts
                    if result.artifacts:
                        self.database.store_artifacts(child_program.id, result.artifacts)

                    # Log evolution trace
                    if self.evolution_tracer:
                        # Retrieve parent program for trace logging
                        parent_program = (
                            self.database.get(result.parent_id) if result.parent_id else None
                        )
                        if parent_program is None and result.parent_id:
                            # The parent can leave the archive (replaced in its MAP-Elites
                            # cell) while its child is being evaluated. Trace the child
                            # anyway, from the parent metrics the worker saw; its code is gone
                            parent_program = SimpleNamespace(
                                id=result.parent_id,
                                code=None,
                                metrics=child_program.metadata.get("parent_metrics") or {},
                                changes_description=None,
                            )
                        if parent_program:
                            # Determine island ID
                            island_id = child_program.metadata.get(
                                "island", self.database.current_island
                            )

                            trace_metadata: Dict[str, Any] = {
                                "iteration_time": result.iteration_time,
                                "changes": child_program.metadata.get("changes", ""),
                                "token_usage": result.token_usage,
                                "evolution_mode": result.evolution_mode,
                                "llm_model": child_program.metadata.get("llm_model"),
                            }
                            if self.bandit_scheduler is not None and bandit_info is not None:
                                trace_metadata["bandit_arm_index"] = bandit_info[0]
                                trace_metadata["bandit_reward"] = bandit_reward
                                trace_metadata["bandit_selection_probabilities"] = (
                                    self.bandit_scheduler.get_selection_probabilities()
                                )

                            self.evolution_tracer.log_trace(
                                iteration=completed_iteration,
                                parent_program=parent_program,
                                child_program=child_program,
                                prompt=result.prompt,
                                llm_response=result.llm_response,
                                artifacts=result.artifacts,
                                island_id=island_id,
                                metadata=trace_metadata,
                            )

                    # Log prompts
                    if result.prompt:
                        self.database.log_prompt(
                            template_key=_prompt_template_key(result.evolution_mode),
                            program_id=child_program.id,
                            prompt=result.prompt,
                            responses=[result.llm_response] if result.llm_response else [],
                            token_usage=result.token_usage,
                        )

                    # Island management
                    # get current program island id
                    island_id = child_program.metadata.get("island", self.database.current_island)
                    # use this to increment island generation
                    self.database.increment_island_generation(island_idx=island_id)

                    # Check migration
                    if self.database.should_migrate():
                        logger.info(f"Performing migration at iteration {completed_iteration}")
                        try:
                            self.database.migrate_programs()
                        finally:
                            record_novelty_usage()
                        self.database.log_island_status()

                    # Log progress
                    logger.info(
                        f"Iteration {completed_iteration}: "
                        f"Program {child_program.id} "
                        f"(parent: {result.parent_id}) "
                        f"completed in {result.iteration_time:.2f}s{token_str}"
                    )

                    if child_program.metrics:
                        logger.info(f"Metrics: {format_metrics_safe(child_program.metrics)}")

                        # Check if this is the first program without combined_score
                        if not hasattr(self, "_warned_about_combined_score"):
                            self._warned_about_combined_score = False

                        if (
                            "combined_score" not in child_program.metrics
                            and not self._warned_about_combined_score
                        ):
                            avg_score = safe_numeric_average(child_program.metrics)
                            logger.warning(
                                f"⚠️  No 'combined_score' metric found in evaluation results. "
                                f"Using average of all numeric metrics ({avg_score:.4f}) for evolution guidance. "
                                f"For better evolution results, please modify your evaluator to return a 'combined_score' "
                                f"metric that properly weights different aspects of program performance."
                            )
                            self._warned_about_combined_score = True

                    # Check for new best
                    is_new_best = self.database.best_program_id == child_program.id
                    if is_new_best:
                        logger.info(
                            f"🌟 New best solution found at iteration {completed_iteration}: "
                            f"{child_program.id}"
                        )

                    checkpoint_checked = True
                    self._checkpoint_if_due(
                        completed_iteration, checkpoint_callback, is_new_best=is_new_best
                    )

                    if not self.token_budget_exhausted and meets_target_score(
                        child_program.metrics, target_score
                    ):
                        logger.info(
                            f"Target score {target_score} reached at iteration {completed_iteration}"
                        )
                        break

                    # Check early stopping
                    if (
                        not self.token_budget_exhausted
                        and early_stopping_enabled
                        and child_program.metrics
                    ):
                        if _is_failed_program_metrics(child_program.metrics):
                            # Failed or timed-out evaluations carry no score. Letting them
                            # into the counter below would poison the best-score baseline
                            # with 0.0 on the first failure and then count every subsequent
                            # failure as "no improvement", so a run that never succeeded
                            # once would exit through the successful-plateau path
                            # (issue #294). Skip them: early stopping only counts
                            # evaluations that actually produced a score. The "error" check
                            # is presence-based (is not None) because evaluators signal
                            # failures both with numeric ({"error": 0.0}) and string values.
                            logger.debug(
                                "Skipping failed evaluation from early stopping count at iteration %s",
                                completed_iteration,
                            )
                        else:
                            # Get the metric to track for early stopping
                            current_score = None
                            if self.config.early_stopping_metric in child_program.metrics:
                                current_score = child_program.metrics[
                                    self.config.early_stopping_metric
                                ]
                            elif self.config.early_stopping_metric == "combined_score":
                                # Default metric not found: calculate fitness score excluding
                                # MAP-Elites feature dimensions (complexity, diversity) so they
                                # do not skew convergence detection.
                                current_score = get_fitness_score(
                                    child_program.metrics,
                                    self.config.database.feature_dimensions,
                                )
                            else:
                                # User specified a custom metric that doesn't exist; exclude
                                # MAP-Elites feature dimensions just like the default fallback.
                                logger.warning(
                                    f"Early stopping metric '{self.config.early_stopping_metric}' not found, using fitness score"
                                )
                                current_score = get_fitness_score(
                                    child_program.metrics,
                                    self.config.database.feature_dimensions,
                                )

                            # Verify score is numeric: exclude boolean flags and non-finite
                            # values from improvement calculations to prevent corrupted
                            # convergence tracking.
                            if fits_in_float(current_score) and math.isfinite(current_score):
                                # Check for improvement
                                if self.config.early_stopping_patience > 0:
                                    improvement = current_score - best_score
                                    if (
                                        current_score > best_score
                                        and improvement >= self.config.convergence_threshold
                                    ):
                                        best_score = current_score
                                        iterations_without_improvement = 0
                                        logger.debug(
                                            f"New best score: {best_score:.4f} (improvement: {improvement:+.4f})"
                                        )
                                    else:
                                        iterations_without_improvement += 1
                                        logger.debug(
                                            f"No improvement: {iterations_without_improvement}/{self.config.early_stopping_patience}"
                                        )

                                    # Check if we should stop
                                    if (
                                        iterations_without_improvement
                                        >= self.config.early_stopping_patience
                                    ):
                                        self.early_stopping_triggered = True
                                        logger.info(
                                            f"🛑 Early stopping triggered at iteration {completed_iteration}: "
                                            f"No improvement for {iterations_without_improvement} iterations "
                                            f"(best score: {best_score:.4f})"
                                        )
                                        break

                                else:
                                    # Event-based early stopping
                                    if current_score == self.config.convergence_threshold:
                                        best_score = current_score
                                        logger.info(
                                            f"🛑 Early stopping (event-based) triggered at iteration {completed_iteration}: "
                                            f"Task successfully solved with score {best_score:.4f}."
                                        )
                                        self.early_stopping_triggered = True
                                        break

            except _CandidateRejected as rejected:
                _record_bandit(valid=False)
                logger.info("Database rejected program %s", rejected)
            except FutureTimeoutError as e:
                if getattr(e, "_openevolve_strategy_error", False):
                    raise
                _record_bandit(valid=False)
                self.last_iteration_error = f"Iteration timed out after {timeout_seconds:g}s"
                logger.error(
                    f"⏰ Iteration {completed_iteration} timed out after "
                    f"{timeout_seconds:g}s (result deadline: {result_timeout_source}). "
                    f"Canceling future and continuing with next iteration."
                )
                # Cancel the future to clean up the process. This is a no-op for
                # a still-running worker (it keeps its pool slot until it exits
                # or the pool is torn down); the point is to release
                # controller-side tracking so evolution can continue.
                future.cancel()
                if self.evolution_tracer:
                    self.evolution_tracer.log_failure(
                        iteration=completed_iteration, error=self.last_iteration_error
                    )
            except Exception as e:
                if getattr(e, "_openevolve_strategy_error", False):
                    raise
                _record_bandit(valid=False)
                self.last_iteration_error = str(e)
                logger.error(f"Error processing result from iteration {completed_iteration}: {e}")
                if self.evolution_tracer:
                    self.evolution_tracer.log_failure(
                        iteration=completed_iteration, error=self.last_iteration_error
                    )
            finally:
                if type(reported_total) is not int or reported_total < 0:
                    missing_usage += 1

            # Defensive fallback for any empty result that neither errored nor produced a child
            if not bandit_updated:
                _record_bandit(valid=False)

            # An iteration that failed, timed out or was rejected still counts towards
            # checkpoint_interval. Otherwise a failure on the interval skips that checkpoint.
            if not checkpoint_checked:
                try:
                    self._checkpoint_if_due(completed_iteration, checkpoint_callback)
                except Exception as e:
                    if getattr(e, "_openevolve_strategy_error", False):
                        raise
                    logger.error(f"Error saving checkpoint at iteration {completed_iteration}: {e}")

            completed_iterations += 1

            # Remove completed iteration from island tracking
            for island_id, iteration_list in island_pending.items():
                if completed_iteration in iteration_list:
                    iteration_list.remove(completed_iteration)
                    break

            if self.token_budget_exhausted:
                continue

            # Submit one replacement task per completion. Custom policies control
            # placement; the default path retains the original balancing logic.
            if self.island_selector is not None:
                if next_iteration < total_iterations and not self.shutdown_event.is_set():
                    island_id = self._select_island(next_iteration, island_pending)
                    future = self._submit_iteration(next_iteration, island_id)
                    _register(future, next_iteration, island_id)
                    if future:
                        next_iteration += 1
            else:
                for island_id in range(self.num_islands):
                    if (
                        len(island_pending[island_id]) < batch_per_island
                        and next_iteration < total_iterations
                        and not self.shutdown_event.is_set()
                    ):
                        future = self._submit_iteration(next_iteration, island_id)
                        _register(future, next_iteration, island_id)
                        if future:
                            next_iteration += 1
                            break  # Only submit one iteration per completion to maintain balance

        # Handle shutdown
        if self.shutdown_event.is_set():
            logger.info("Shutdown requested, canceling remaining evaluations...")
            for future in pending_futures.values():
                future.cancel()

        # Log completion reason
        if self.token_budget_exhausted and not self.shutdown_event.is_set():
            logger.info(
                "Evolution stopped at token budget: %d/%d tokens, overshoot=%d",
                usage["total_tokens"],
                limit,
                usage["total_tokens"] - limit,
            )
        elif self.early_stopping_triggered:
            logger.info("✅ Evolution completed - Early stopping triggered due to convergence")
        elif self.shutdown_event.is_set():
            logger.info("✅ Evolution completed - Shutdown requested")
        else:
            logger.info("✅ Evolution completed - Maximum iterations reached")

        self.completed_iterations = completed_iterations
        self.successful_iterations = successful_iterations
        self.length_rejected_iterations = length_rejected_iterations
        self.pre_eval_rejected_iterations = pre_eval_rejected_iterations
        # An interrupted run is not a failed one. Evaluated here, before stop()
        # sets the shutdown event as part of normal cleanup.
        self.produced_no_candidates = (
            completed_iterations > 0
            and successful_iterations == 0
            and pre_eval_rejected_iterations == 0
            and not self.shutdown_event.is_set()
        )
        if length_rejected_iterations > 0 and (
            self.produced_no_candidates
            or length_rejected_iterations * 2 >= max(completed_iterations, 1)
        ):
            logger.warning(
                f"{length_rejected_iterations}/{completed_iterations} iterations were rejected "
                f"pre-evaluation because generated code exceeded max_code_length="
                f"{self.config.max_code_length}. Increase `max_code_length` in config if evolving "
                "larger programs."
            )
        if self.produced_no_candidates:
            logger.error(
                f"❌ None of the {completed_iterations} iterations produced a candidate program. "
                f"Last error: {self.last_iteration_error}"
            )

        if limit is not None and missing_usage:
            logger.warning(
                "Missing token totals for %d iteration(s). Usage may be incomplete.",
                missing_usage,
            )
        if usage["calls"]:
            logger.info(
                "📊 Total LLM Token Usage (%(calls)d calls): total_tokens=%(total_tokens)d "
                "(prompt_tokens=%(prompt_tokens)d, completion_tokens=%(completion_tokens)d)",
                usage,
            )
            by_source = {name: part["total_tokens"] for name, part in usage_by_source.items()}
            # Usage that no call site tagged, or that a checkpoint saved before the split holds
            by_source["other"] = usage["total_tokens"] - sum(by_source.values())
            logger.info(
                "📊 Tokens by source: %s",
                ", ".join(f"{name}={tokens}" for name, tokens in by_source.items()),
            )
            if by_source["other"] < 0:
                logger.warning("Per-source token usage exceeds the run total. Counters are wrong.")

        if pre_eval_rejected_iterations > 0:
            logger.info(
                f"🛡️ {pre_eval_rejected_iterations}/{completed_iterations} iterations were "
                "rejected by the pre-evaluation novelty check; those candidates were "
                "not evaluated (compute saved)."
            )

        if self.bandit_scheduler is not None:
            logger.info(self.bandit_scheduler.format_status())

        return self.database.get_best_program()

    def _submit_iteration(
        self, iteration: int, island_id: Optional[int] = None
    ) -> Optional[Future]:
        """Submit an iteration to the process pool, optionally pinned to a specific island"""
        try:
            # Use specified island or current island
            target_island = island_id if island_id is not None else self.database.current_island

            # Use thread-safe sampling that doesn't modify shared state
            # This fixes the race condition from GitHub issue #246
            inspiration_count = self.config.prompt.num_inspirations
            if inspiration_count is None:
                inspiration_count = self.config.prompt.num_diverse_programs
            parent, inspirations = self.database.sample_from_island(
                island_id=target_island,
                num_inspirations=inspiration_count,
            )

            # Create minimal scoped database snapshot for this worker iteration
            inspiration_ids = [insp.id for insp in inspirations]
            db_snapshot = self._create_database_snapshot(
                parent_id=parent.id,
                inspiration_ids=inspiration_ids,
                target_island=target_island,
            )
            db_snapshot["sampling_island"] = target_island  # Mark which island this is for

            selected_model_index: Optional[int] = None
            parent_score: Optional[float] = None
            if self.bandit_scheduler is not None:
                selected_model_index = self.bandit_scheduler.select_arm()
                db_snapshot["selected_model_index"] = selected_model_index
                if parent.metrics and not _is_failed_program_metrics(parent.metrics):
                    score = get_fitness_score(
                        parent.metrics, self.config.database.feature_dimensions
                    )
                    if math.isfinite(score):
                        parent_score = score

            # Submit to process pool
            future = self.executor.submit(
                _run_iteration_worker,
                iteration,
                db_snapshot,
                parent.id,
                [insp.id for insp in inspirations],
            )

            if self.bandit_scheduler is not None and selected_model_index is not None:
                self._pending_bandit_info[iteration] = (selected_model_index, parent_score)

            return future

        except Exception as e:
            if getattr(e, "_openevolve_strategy_error", False):
                raise
            logger.error(f"Error submitting iteration {iteration}: {e}")
            return None
