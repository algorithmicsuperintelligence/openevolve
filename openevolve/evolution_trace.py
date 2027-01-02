"""
Evolution trace logging for OpenEvolve

This module provides functionality to log detailed traces of program evolution,
capturing state-action-reward transitions for RL training and analysis.
"""

import base64
import json
import logging
import math
import time
from copy import deepcopy
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from openevolve.utils.trace_export_utils import (
    append_trace_jsonl,
    append_traces_jsonl,
    export_traces,
    export_traces_json,
    export_traces_jsonl,
    load_traces,
)

logger = logging.getLogger(__name__)


def _json_safe_artifacts(value: Any) -> Any:
    """Recursively normalize bytes and numpy payloads inside trace artifacts.

    EvaluationResult.artifacts is Dict[str, Union[str, bytes]] and is passed
    unchanged to EvolutionTracer.log_trace(), so binary artifacts end up in the
    trace. json.dump() rejects bytes, which made every JSON/JSONL (and HDF5 dict)
    export raise TypeError. Use the same {"__bytes__": base64} encoding that the
    database uses for checkpoints, so the payload stays lossless.

    Evaluators also attach numpy payloads (grids, per-case scores) despite the
    type hint. Those are not JSON serializable either, and log_trace() swallows
    the resulting TypeError, silently stopping tracing for the rest of the run.
    """
    t = type(value)
    if t is str or t is int or t is float or t is bool or value is None:
        return value
    if isinstance(value, np.generic):
        return _json_safe_artifacts(value.item())
    if isinstance(value, np.ndarray):
        return _json_safe_artifacts(value.tolist())
    if t is bytes or isinstance(value, bytes):
        return {"__bytes__": base64.b64encode(value).decode("ascii")}
    if t is dict or isinstance(value, dict):
        return {key: _json_safe_artifacts(item) for key, item in value.items()}
    if t is list or t is tuple or isinstance(value, (list, tuple)):
        return [_json_safe_artifacts(item) for item in value]
    return value


@dataclass
class EvolutionTrace:
    """Represents a single evolution trace entry"""

    iteration: int
    timestamp: float
    parent_id: str
    child_id: str
    parent_metrics: Dict[str, Any]
    child_metrics: Dict[str, Any]
    parent_code: Optional[str] = None
    child_code: Optional[str] = None
    parent_changes_description: Optional[str] = None
    child_changes_description: Optional[str] = None
    code_diff: Optional[str] = None
    prompt: Optional[Dict[str, str]] = None
    llm_response: Optional[str] = None
    improvement_delta: Optional[Dict[str, float]] = None
    island_id: Optional[int] = None
    generation: Optional[int] = None
    artifacts: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert trace to dictionary format, JSON-safe for binary artifacts."""
        values = self.__dict__
        if type(self) is EvolutionTrace:
            trace = {
                name: val for name in _TRACE_FIELD_NAMES if (val := values.get(name)) is not None
            }
        else:
            trace = {f.name: val for f in fields(self) if (val := values.get(f.name)) is not None}
        if "artifacts" in trace:
            trace["artifacts"] = _json_safe_artifacts(trace["artifacts"])
        return trace

    def calculate_improvement(self) -> Dict[str, float]:
        """Calculate improvement deltas between parent and child metrics"""
        improvement = {}
        for key in self.child_metrics:
            if key in self.parent_metrics:
                parent_val = self.parent_metrics[key]
                child_val = self.child_metrics[key]
                if (
                    isinstance(parent_val, (int, float))
                    and isinstance(child_val, (int, float))
                    and not isinstance(parent_val, bool)
                    and not isinstance(child_val, bool)
                ):
                    try:
                        delta = float(child_val) - float(parent_val)
                    except (ValueError, TypeError, OverflowError):
                        continue
                    if math.isfinite(delta):
                        improvement[key] = delta
        return improvement


_TRACE_FIELD_NAMES: Tuple[str, ...] = tuple(f.name for f in fields(EvolutionTrace))


class EvolutionTracer:
    """Manages evolution trace logging with support for multiple formats"""

    def __init__(
        self,
        output_path: Optional[str] = None,
        format: str = "jsonl",
        include_code: bool = False,
        include_prompts: bool = True,
        enabled: bool = True,
        buffer_size: int = 10,
        compress: bool = False,
        include_changes_description: bool = True,
        include_failures: bool = False,
    ):
        """
        Initialize the evolution tracer

        Args:
            output_path: Path to save trace data
            format: Output format ('jsonl', 'json', 'hdf5')
            include_code: Whether to include full code in traces
            include_prompts: Whether to include prompts and LLM responses
            enabled: Whether tracing is enabled
            buffer_size: Number of traces to buffer before writing
            compress: Whether to compress output files
            include_changes_description: Whether to include per-program changes descriptions
            include_failures: Whether to record failed iterations (see log_failure)
        """
        self.enabled = enabled
        self.format = format
        self.include_code = include_code
        self.include_prompts = include_prompts
        self.include_changes_description = include_changes_description
        self.include_failures = include_failures
        self.compress = compress
        self.buffer_size = buffer_size

        # Track statistics
        self.stats = {
            "total_traces": 0,
            "improvement_count": 0,
            "total_improvement": {},
            "best_improvement": {},
            "worst_decline": {},
        }

        if not self.enabled:
            logger.info("Evolution tracing is disabled")
            return

        # Set up output path
        if output_path:
            self.output_path = Path(output_path)
        else:
            self.output_path = Path(f"evolution_trace.{format}")

        # Add compression extension if needed (avoid doubling an existing .gz suffix)
        if self.compress and format == "jsonl":
            if self.output_path.suffix != ".gz":
                self.output_path = self.output_path.with_suffix(".jsonl.gz")

        # Create parent directory if needed
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Failed iterations have no child program, so they go to their own JSONL file rather
        # than into the trace, whose records (and exports) all describe a parent/child pair
        name = self.output_path.name.removesuffix(".gz")
        suffix = ".jsonl.gz" if self.compress else ".jsonl"
        self.failures_path = self.output_path.with_name(f"{Path(name).stem}_failures{suffix}")

        # Initialize buffer for batched writing
        self.buffer: List[EvolutionTrace] = []

        # JSON and HDF5 files are rewritten as a whole on close, so a resumed run has to keep
        # the traces that are already there. JSONL appends to the file instead.
        self.previous_traces: List[Dict[str, Any]] = []
        if format in ("json", "hdf5") and self.output_path.exists():
            try:
                loaded, _ = load_traces(self.output_path, format=format)
                self.previous_traces = _json_safe_artifacts(loaded)
            except Exception as e:
                logger.warning(f"Could not read existing traces from {self.output_path}: {e}")

        # For JSON format, keep all traces in memory
        if format == "json":
            self.json_traces = []

        logger.info(f"Evolution tracer initialized: {self.output_path}")

    def log_trace(
        self,
        iteration: int,
        parent_program: Any,
        child_program: Any,
        prompt: Optional[Dict[str, str]] = None,
        llm_response: Optional[str] = None,
        artifacts: Optional[Dict[str, Any]] = None,
        island_id: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Log an evolution trace entry

        Args:
            iteration: Current iteration number
            parent_program: Parent program object
            child_program: Child program object
            prompt: Prompt used for evolution
            llm_response: LLM response
            artifacts: Any artifacts from evaluation
            island_id: Island ID if using island-based evolution
            metadata: Additional metadata
        """
        if not self.enabled:
            return

        try:
            # Create trace entry
            trace = EvolutionTrace(
                iteration=iteration,
                timestamp=time.time(),
                parent_id=parent_program.id,
                child_id=child_program.id,
                parent_metrics=deepcopy(parent_program.metrics),
                child_metrics=deepcopy(child_program.metrics),
                island_id=island_id,
                generation=child_program.generation,
                artifacts=deepcopy(artifacts),
                metadata=deepcopy(metadata),
            )

            # Optionally include code
            if self.include_code:
                trace.parent_code = parent_program.code
                trace.child_code = child_program.code

            # Changes descriptions (large-codebase mode)
            if self.include_changes_description:
                trace.parent_changes_description = getattr(
                    parent_program, "changes_description", None
                )
                trace.child_changes_description = getattr(
                    child_program, "changes_description", None
                )

            # Optionally include prompts
            if self.include_prompts:
                trace.prompt = deepcopy(prompt)
                trace.llm_response = llm_response

            # Calculate improvement
            trace.improvement_delta = trace.calculate_improvement()

            # Update statistics
            self._update_stats(trace)

            # Add to buffer
            self.buffer.append(trace)

            # For JSON format, also keep in memory
            if self.format == "json":
                self.json_traces.append(trace)

            # Write if buffer is full
            if len(self.buffer) >= self.buffer_size:
                self.flush()

        except Exception as e:
            logger.error(f"Error logging evolution trace: {e}")

    def log_failure(
        self,
        iteration: int,
        error: str,
        parent_id: Optional[str] = None,
        evolution_mode: Optional[str] = None,
        prompt: Optional[Dict[str, str]] = None,
        llm_response: Optional[str] = None,
        token_usage: Optional[Dict[str, Any]] = None,
        island_id: Optional[int] = None,
    ) -> None:
        """
        Record an iteration that did not yield a child program, including ones that timed
        out or whose worker crashed (those have no prompt, response or mode to report)

        Written straight to failures_path (no buffering) when include_failures is set.
        The prompt and response are kept only when include_prompts is also set.
        """
        if not self.enabled or not self.include_failures:
            return

        record = {
            "iteration": iteration,
            "timestamp": time.time(),
            "error": error,
            "parent_id": parent_id,
            "evolution_mode": evolution_mode,
            "island_id": island_id,
            "token_usage": token_usage,
        }
        if self.include_prompts:
            record["prompt"] = prompt
            record["llm_response"] = llm_response
        try:
            append_trace_jsonl(record, self.failures_path, compress=self.compress)
        except Exception as e:
            logger.error(f"Error logging failed iteration: {e}")

    def _update_stats(self, trace: EvolutionTrace):
        """Update running statistics"""
        self.stats["total_traces"] += 1

        if trace.improvement_delta:
            # Check if there's improvement in combined_score
            if "combined_score" in trace.improvement_delta:
                delta = trace.improvement_delta["combined_score"]
                if delta > 0:
                    self.stats["improvement_count"] += 1

            # Track cumulative improvements
            for metric, delta in trace.improvement_delta.items():
                if metric not in self.stats["total_improvement"]:
                    self.stats["total_improvement"][metric] = 0
                    self.stats["best_improvement"][metric] = delta
                    self.stats["worst_decline"][metric] = delta

                self.stats["total_improvement"][metric] += delta

                if delta > self.stats["best_improvement"][metric]:
                    self.stats["best_improvement"][metric] = delta
                if delta < self.stats["worst_decline"][metric]:
                    self.stats["worst_decline"][metric] = delta

    def flush(self):
        """Write buffered traces to file"""
        if not self.enabled or not self.buffer:
            return

        try:
            if self.format == "jsonl":
                # Append the entire buffered batch in one file open and gzip stream
                append_traces_jsonl(self.buffer, self.output_path, compress=self.compress)
                self.buffer.clear()
            elif self.format == "json":
                # For JSON, we'll write everything at close
                pass  # Traces already added to json_traces
            elif self.format == "hdf5":
                # For HDF5, we need to write everything at once
                # So we'll keep accumulating until close
                pass

        except Exception as e:
            logger.error(f"Error flushing traces to file: {e}")

    def get_statistics(self) -> Dict[str, Any]:
        """Get current tracing statistics"""
        return {
            **self.stats,
            "improvement_rate": (
                self.stats["improvement_count"] / self.stats["total_traces"]
                if self.stats["total_traces"] > 0
                else 0
            ),
        }

    def close(self):
        """Close the tracer and flush remaining data"""
        if not self.enabled:
            return

        # Flush any remaining traces
        self.flush()

        # For JSON and HDF5, write everything at close
        if self.format == "json" and hasattr(self, "json_traces"):
            all_traces = self.previous_traces + self.json_traces
            metadata = {
                "created_at": time.time(),
                "include_code": self.include_code,
                "include_prompts": self.include_prompts,
                "include_changes_description": getattr(self, "include_changes_description", True),
                "total_traces": len(all_traces),
            }
            export_traces_json(all_traces, self.output_path, metadata=metadata)
        elif self.format == "hdf5":
            # Export all buffered traces
            all_traces = self.previous_traces + self.buffer
            if all_traces:
                metadata = {
                    "created_at": time.time(),
                    "include_code": self.include_code,
                    "include_prompts": self.include_prompts,
                    "include_changes_description": getattr(
                        self, "include_changes_description", True
                    ),
                }
                export_traces(all_traces, self.output_path, format="hdf5", metadata=metadata)

        # Log final statistics
        stats = self.get_statistics()
        logger.info(f"Evolution tracing complete. Total traces: {stats['total_traces']}")
        logger.info(f"Improvement rate: {stats['improvement_rate']:.2%}")

        if stats["best_improvement"]:
            logger.info(f"Best improvements: {stats['best_improvement']}")
        if stats["worst_decline"]:
            logger.info(f"Worst declines: {stats['worst_decline']}")

    def __enter__(self):
        """Context manager entry"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()


def extract_evolution_trace_from_checkpoint(
    checkpoint_dir: Union[str, Path],
    output_path: Optional[str] = None,
    format: str = "jsonl",
    include_code: bool = True,
    include_prompts: bool = True,
    include_changes_description: bool = True,
) -> List[EvolutionTrace]:
    """
    Extract evolution traces from an existing checkpoint directory

    Args:
        checkpoint_dir: Path to checkpoint directory
        output_path: Optional path to save extracted traces
        format: Output format ('jsonl', 'json')
        include_code: Whether to include code in traces
        include_prompts: Whether to include prompts in traces

    Returns:
        List of EvolutionTrace objects
    """
    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint directory {checkpoint_dir} not found")

    programs_dir = checkpoint_path / "programs"
    if not programs_dir.exists():
        raise FileNotFoundError(f"Programs directory not found in {checkpoint_dir}")

    logger.info(f"Extracting evolution traces from {checkpoint_dir}")

    # Load all programs
    programs = {}
    program_files = list(programs_dir.glob("*.json"))

    for prog_file in program_files:
        try:
            with open(prog_file, "r") as f:
                prog_data = json.load(f)
                programs[prog_data["id"]] = prog_data
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Error loading program from {prog_file}: {e}")
            continue

    logger.info(f"Loaded {len(programs)} programs from checkpoint")

    # Build parent-child traces
    traces = []
    for prog_id, prog in programs.items():
        # Skip programs without parents
        parent_id = prog.get("parent_id")
        if not parent_id or parent_id not in programs:
            continue

        parent = programs[parent_id]

        # Create trace entry
        parent_desc = parent.get("changes_description")
        if not parent_desc:
            parent_desc = (parent.get("metadata", {}) or {}).get("changes_description") or (
                parent.get("metadata", {}) or {}
            ).get("changes")

        child_desc = prog.get("changes_description")
        if not child_desc:
            child_desc = (prog.get("metadata", {}) or {}).get("changes_description") or (
                prog.get("metadata", {}) or {}
            ).get("changes")

        trace = EvolutionTrace(
            iteration=prog.get("iteration_found", 0),
            timestamp=prog.get("timestamp", 0),
            parent_id=parent_id,
            child_id=prog_id,
            parent_metrics=parent.get("metrics", {}),
            child_metrics=prog.get("metrics", {}),
            generation=prog.get("generation", 0),
            island_id=prog.get("metadata", {}).get("island"),
            parent_changes_description=parent_desc if include_changes_description else None,
            child_changes_description=child_desc if include_changes_description else None,
            metadata=prog.get("metadata", {}),
        )

        # Add code if requested
        if include_code:
            trace.parent_code = parent.get("code", "")
            trace.child_code = prog.get("code", "")

        # Add prompts if available and requested. Checkpointed programs store them
        # as {template_key: {"system", "user", "responses"}}; take the template
        # entry for this iteration.
        if include_prompts:
            prompts = prog.get("prompts") or {}
            for prompt_data in prompts.values():
                if not isinstance(prompt_data, dict):
                    continue
                trace.prompt = {
                    key: prompt_data[key] for key in ("system", "user") if key in prompt_data
                } or None
                responses = prompt_data.get("responses") or []
                trace.llm_response = responses[0] if responses else None
                break

        # Calculate improvement
        trace.improvement_delta = trace.calculate_improvement()

        traces.append(trace)

    # Sort traces by iteration
    traces.sort(key=lambda x: (x.iteration, x.timestamp))

    logger.info(f"Extracted {len(traces)} evolution traces")

    # Save to file if output path provided
    if output_path:
        metadata = {
            "total_traces": len(traces),
            "extracted_at": time.time(),
            "source": "checkpoint",
        }
        export_traces(traces, output_path, format=format, metadata=metadata)
        logger.info(f"Saved {len(traces)} traces to {output_path}")

    return traces


def extract_full_lineage_traces(
    checkpoint_dir: Union[str, Path], output_path: Optional[str] = None, format: str = "json"
) -> List[Dict[str, Any]]:
    """
    Extract complete evolution traces with full lineage chains and prompts/actions

    This function builds the complete evolution history for each program,
    tracing back through all ancestors to create full lineage chains.

    Args:
        checkpoint_dir: Path to checkpoint directory
        output_path: Optional path to save extracted traces
        format: Output format ('json' or 'jsonl')

    Returns:
        List of lineage trace dictionaries
    """
    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint directory {checkpoint_dir} not found")

    programs_dir = checkpoint_path / "programs"
    if not programs_dir.exists():
        raise FileNotFoundError(f"Programs directory not found in {checkpoint_dir}")

    logger.info(f"Extracting full lineage traces from {checkpoint_dir}")

    # Load all programs
    programs = {}
    program_files = list(programs_dir.glob("*.json"))

    for prog_file in program_files:
        try:
            with open(prog_file, "r") as f:
                prog_data = json.load(f)
                programs[prog_data["id"]] = prog_data
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Error loading program from {prog_file}: {e}")
            continue

    logger.info(f"Loaded {len(programs)} programs from checkpoint")

    # Build lineage traces for each program in O(N) amortized time.
    # Only acyclic ancestor chains are memoized so cyclic parent_id links
    # terminate cleanly instead of looping infinitely, and each unique
    # (parent_id, child_id) improvement step is constructed once.
    ancestor_ids: Dict[str, List[str]] = {}
    step_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
    traces: List[Dict[str, Any]] = []

    for program_id, program in programs.items():
        if program_id in ancestor_ids:
            lineage_ids = ancestor_ids[program_id]
        else:
            trail: List[str] = []
            trail_index: Dict[str, int] = {}
            cur_id = program_id
            hit_cycle = False
            prefix: Optional[List[str]] = None

            while True:
                trail.append(cur_id)
                trail_index[cur_id] = len(trail) - 1
                parent_id = programs[cur_id].get("parent_id")
                if not parent_id or parent_id not in programs:
                    break
                if parent_id in ancestor_ids:
                    prefix = ancestor_ids[parent_id]
                    break
                if parent_id in trail_index:
                    hit_cycle = True
                    break
                cur_id = parent_id

            rev_trail = trail[::-1]
            if prefix is not None:
                lineage_ids = prefix + rev_trail
            else:
                lineage_ids = rev_trail

            if not hit_cycle:
                trail_len = len(trail)
                for idx, node_id in enumerate(trail):
                    # In chronological order (oldest -> youngest), node_id sits at
                    # rev_trail[: trail_len - idx] after any shared prefix.
                    suffix = rev_trail[: trail_len - idx]
                    ancestor_ids[node_id] = prefix + suffix if prefix is not None else suffix

        # Only add traces that have improvement steps
        if len(lineage_ids) < 2:
            continue

        # Extract improvement steps with actions (reusing computed step dicts per edge)
        improvements: List[Dict[str, Any]] = []
        for i in range(len(lineage_ids) - 1):
            parent_id = lineage_ids[i]
            child_id = lineage_ids[i + 1]
            cache_key = (parent_id, child_id)
            improvement = step_cache.get(cache_key)
            if improvement is None or (hit_cycle and improvement["step"] != i):
                parent = programs[parent_id]
                child = programs[child_id]

                # Extract the action (prompt and response) from child's data
                # A checkpoint stores None for a program without prompts, such as a migrated copy
                prompts = child.get("prompts") or {}
                action = None

                # Get the prompt used (could be diff_user, full_rewrite_user, or other templates)
                for template_key, prompt_data in prompts.items():
                    action = {
                        "template": template_key,
                        "system_prompt": prompt_data.get("system", ""),
                        "user_prompt": prompt_data.get("user", ""),
                        "llm_response": (
                            prompt_data.get("responses", [""])[0]
                            if prompt_data.get("responses")
                            else ""
                        ),
                    }
                    break  # Take the first prompt found

                # Calculate improvements for each metric
                improvement_deltas = {}
                child_metrics = child.get("metrics")
                parent_metrics = parent.get("metrics")
                if child_metrics and parent_metrics:
                    for metric, child_val in child_metrics.items():
                        if metric in parent_metrics:
                            parent_val = parent_metrics[metric]
                            if (
                                isinstance(parent_val, (int, float))
                                and isinstance(child_val, (int, float))
                                and not isinstance(parent_val, bool)
                                and not isinstance(child_val, bool)
                            ):
                                try:
                                    delta = float(child_val) - float(parent_val)
                                except (ValueError, TypeError, OverflowError):
                                    continue
                                if math.isfinite(delta):
                                    improvement_deltas[metric] = delta

                improvement = {
                    "step": i,
                    "parent_id": parent["id"],
                    "child_id": child["id"],
                    "parent_metrics": parent.get("metrics", {}),
                    "child_metrics": child.get("metrics", {}),
                    "improvement": improvement_deltas,
                    "generation": child.get("generation", 0),
                    "iteration_found": child.get("iteration_found", 0),
                    "changes_description": (
                        child.get("changes_description")
                        or (child.get("metadata", {}) or {}).get("changes_description")
                        or (child.get("metadata", {}) or {}).get("changes")
                        or ""
                    ),
                    "island_id": child.get("metadata", {}).get("island"),
                    "action": action,  # The prompt/response that led to this improvement
                }
                if not hit_cycle:
                    step_cache[cache_key] = improvement
            improvements.append(improvement)

        trace = {
            "final_program_id": program_id,
            "final_metrics": program.get("metrics", {}),
            "final_changes_description": (
                program.get("changes_description")
                or (program.get("metadata", {}) or {}).get("changes_description")
                or (program.get("metadata", {}) or {}).get("changes")
                or ""
            ),
            "generation_depth": len(lineage_ids),
            "total_iterations": program.get("iteration_found", 0),
            "improvement_steps": improvements,
            "metadata": {
                "language": program.get("language", ""),
                "timestamp": program.get("timestamp", 0),
            },
        }
        traces.append(trace)

    # Sort traces by generation depth (most evolved first)
    traces.sort(key=lambda x: x["generation_depth"], reverse=True)

    logger.info(f"Extracted {len(traces)} lineage traces")

    # Save to file if output path provided
    if output_path:
        if format == "json":
            metadata = {
                "total_traces": len(traces),
                "extracted_at": time.time(),
                "source": "checkpoint",
                "type": "full_lineage",
            }
            export_traces_json(traces, output_path, metadata=metadata)
        elif format == "jsonl":
            export_traces_jsonl(traces, output_path)
        else:
            raise ValueError(f"Unsupported format: {format}. Use 'json' or 'jsonl'")

        logger.info(f"Saved {len(traces)} lineage traces to {output_path}")

    return traces
