"""
Program database for OpenEvolve
"""

import asyncio
import base64
import copy
import heapq
import json
import logging
import math
import os
import random
import shutil
import threading
import time
import uuid
from collections.abc import Hashable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from numbers import Integral
from types import MappingProxyType

# FileLock removed - no longer needed with threaded parallel processing
from typing import Any, Coroutine, Dict, List, Optional, Sequence, Set, Tuple, Union
from urllib.parse import quote, unquote

import numpy as np

from openevolve.config import DatabaseConfig
from openevolve.lexicase import EpsilonLexicaseSelector
from openevolve.population import (
    ArchiveDecision,
    MigrationMove,
    PopulationSnapshot,
    PopulationStrategy,
    ProgramState,
)
from openevolve.utils.code_utils import calculate_edit_distance
from openevolve.utils.metrics_utils import (
    fits_in_float,
    get_fitness_score,
    is_failed_evaluation,
    safe_numeric_average,
)

logger = logging.getLogger(__name__)

# Where an LLM call is made, and so which counter its usage goes into
USAGE_SOURCES = ("proposal", "evaluator", "novelty")


@contextmanager
def _strategy_boundary():
    """Tag strategy failures without replacing their exception chain."""
    try:
        yield
    except Exception as exc:
        exc._openevolve_strategy_error = True
        raise


def _safe_sum_metrics(metrics: Dict[str, Any]) -> float:
    """Safely sum only numeric metric values, ignoring strings, bools, and NaNs"""
    numeric_values = []
    for v in metrics.values():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            fval = float(v)
            if not math.isnan(fval):
                numeric_values.append(fval)
    return sum(numeric_values) if numeric_values else 0.0


def _safe_avg_metrics(metrics: Dict[str, Any]) -> float:
    """Safely calculate average of only numeric metric values"""
    numeric_values = []
    for v in metrics.values():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            fval = float(v)
            if not math.isnan(fval):
                numeric_values.append(fval)
    return sum(numeric_values) / max(1, len(numeric_values)) if numeric_values else 0.0


def _copy_field_value(value: Any) -> Any:
    """
    Produce the same value dataclasses.asdict() would produce for one field.

    asdict() walks every node through _asdict_inner() and copy.deepcopy(), which is
    a large amount of dispatch for the plain str/int/float/dict/list values a Program
    actually holds. The fast paths below cover those; anything else falls back to the
    same helpers asdict() itself would use, so the result is unchanged.
    """
    t = type(value)
    if t is str or t is int or t is float or t is bool or value is None:
        return value
    if t is dict:
        return {k: _copy_field_value(v) for k, v in value.items()}
    if t is list:
        return [_copy_field_value(v) for v in value]
    if t is tuple:
        return tuple(_copy_field_value(v) for v in value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, np.generic):
        # numpy scalars (np.float64, np.int64, np.bool_, ...) are not JSON
        # serializable; evaluators that return them would otherwise break
        # checkpointing, which json.dumps() the Program.to_dict() output.
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return copy.deepcopy(value)


@dataclass
class Program:
    """Represents a program in the database"""

    # Program identification
    id: str
    code: str
    changes_description: str = (
        ""  # compact program changes description (via LLM) stored per program
    )
    language: str = "python"

    # Evolution information
    parent_id: Optional[str] = None
    generation: int = 0
    timestamp: float = field(default_factory=time.time)
    iteration_found: int = 0  # Track which iteration this program was found

    # Performance metrics
    metrics: Dict[str, float] = field(default_factory=dict)

    # Derived features
    complexity: float = 0.0
    diversity: float = 0.0

    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Prompts
    prompts: Optional[Dict[str, Any]] = None

    # Artifact storage
    artifacts_json: Optional[str] = None  # JSON-serialized small artifacts
    artifact_dir: Optional[str] = None  # Path to large artifact files

    # Embedding vector for novelty rejection sampling
    embedding: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation"""
        values = self.__dict__
        return {name: _copy_field_value(values[name]) for name in _PROGRAM_FIELD_NAMES}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Program":
        """Create from dictionary representation"""
        # old DBs don't have changes_description (backward-compatibility)
        if "changes_description" not in data:
            metadata = data.get("metadata") or {}
            if isinstance(metadata, dict):
                data = {
                    **data,
                    "changes_description": metadata.get("changes_description")
                    or metadata.get("changes")
                    or "empty",
                }
            else:
                data = {**data, "changes_description": "empty"}

        # Get the valid field names for the Program dataclass
        valid_fields = _PROGRAM_FIELD_SET if cls is Program else {f.name for f in fields(cls)}

        # Filter the data to only include valid fields
        filtered_data = {k: v for k, v in data.items() if k in valid_fields}

        # Log if we're filtering out any fields
        if len(filtered_data) != len(data):
            filtered_out = set(data.keys()) - set(filtered_data.keys())
            logger.debug(f"Filtered out unsupported fields when loading Program: {filtered_out}")

        return cls(**filtered_data)


# Field order and set of Program, resolved once. to_dict() and from_dict() walk
# these instead of calling dataclasses.fields() on every call.
_PROGRAM_FIELD_NAMES = tuple(f.name for f in fields(Program))
_PROGRAM_FIELD_SET = frozenset(_PROGRAM_FIELD_NAMES)

# Target byte size per L2-tiled SGEMV chunk (~1 MiB stays inside private L2 cache
# on modern CPUs and avoids multi-threaded BLAS barrier contention on high-core hosts).
_SGEMV_TARGET_CHUNK_BYTES = 1024 * 1024


def _cosine_similarity_vectors(vec1: List[float], vec2: List[float]) -> float:
    """Cosine similarity between two embedding vectors.

    Adapted from SakanaAI/ShinkaEvolve (Apache-2.0 License)
    Original source: https://github.com/SakanaAI/ShinkaEvolve/blob/main/shinka/database/dbase.py#L1452
    """
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 0.0

    arr1 = np.array(vec1, dtype=np.float32)
    arr2 = np.array(vec2, dtype=np.float32)

    norm_a = np.linalg.norm(arr1)
    norm_b = np.linalg.norm(arr2)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(np.dot(arr1, arr2) / (norm_a * norm_b))


class _IslandEmbeddingIndex:
    """Contiguous float32 unit-vector matrix for L2-tiled BLAS novelty search.

    Maintains a growable row-major float32 matrix of unit-normalized embeddings
    for one embedding dimension on an island. Incremental add/remove is O(D) /
    O(1) swap-with-last, and queries run L2-cache-tiled SGEMV followed by exact
    ``_cosine_similarity_vectors`` verification on candidates near or above the
    similarity threshold.
    """

    __slots__ = (
        "dim",
        "_chunk_rows",
        "_pids",
        "_pid_to_row",
        "_raw_refs",
        "_unit_matrix",
        "_count",
        "_known_ids",
    )

    def __init__(self, dim: int, initial_capacity: int = 64) -> None:
        self.dim = dim
        self._chunk_rows = max(64, _SGEMV_TARGET_CHUNK_BYTES // max(1, dim * 4))
        cap = max(16, initial_capacity)
        self._pids: List[str] = []
        self._pid_to_row: Dict[str, int] = {}
        self._raw_refs: List[Optional[List[float]]] = []
        self._unit_matrix: np.ndarray = np.empty((cap, dim), dtype=np.float32)
        self._count: int = 0
        self._known_ids: Set[str] = set()

    def __len__(self) -> int:
        return self._count

    def _grow(self, min_cap: int) -> None:
        new_cap = self._unit_matrix.shape[0]
        while new_cap < min_cap:
            new_cap *= 2
        new_mat = np.empty((new_cap, self.dim), dtype=np.float32)
        new_mat[: self._count] = self._unit_matrix[: self._count]
        self._unit_matrix = new_mat

    def upsert(self, pid: str, embedding: Optional[List[float]]) -> None:
        self._known_ids.add(pid)
        if not embedding or len(embedding) != self.dim:
            self._remove_row(pid)
            return
        vec = np.asarray(embedding, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            self._remove_row(pid)
            return
        unit_vec = vec / norm

        row = self._pid_to_row.get(pid)
        if row is None:
            if self._count >= self._unit_matrix.shape[0]:
                self._grow(self._count + 1)
            row = self._count
            self._count += 1
            self._pids.append(pid)
            self._pid_to_row[pid] = row
            self._raw_refs.append(embedding)
        else:
            self._raw_refs[row] = embedding
        self._unit_matrix[row] = unit_vec

    def _remove_row(self, pid: str) -> None:
        row = self._pid_to_row.pop(pid, None)
        if row is None:
            return
        last = self._count - 1
        self._count = last
        if row != last:
            moved_pid = self._pids[last]
            self._pids[row] = moved_pid
            self._pid_to_row[moved_pid] = row
            self._raw_refs[row] = self._raw_refs[last]
            self._unit_matrix[row] = self._unit_matrix[last]
        self._pids.pop()
        self._raw_refs.pop()

    def remove(self, pid: str) -> None:
        self._known_ids.discard(pid)
        self._remove_row(pid)

    def sync(self, island_ids: Set[str], programs: Dict[str, Program]) -> None:
        """Incrementally synchronize index state with ``island_ids`` and ``programs``."""
        if island_ids == self._known_ids:
            return
        for pid in self._known_ids - island_ids:
            self.remove(pid)
        for pid in island_ids - self._known_ids:
            self._known_ids.add(pid)
            prog = programs.get(pid)
            emb = prog.embedding if prog is not None else None
            if not emb:
                if prog is not None:
                    logger.warning(f"Program {prog.id} has no embedding, skipping similarity check")
                continue
            if len(emb) == self.dim:
                self.upsert(pid, emb)

    def find_most_similar(
        self, query_emb: List[float], threshold: float
    ) -> Tuple[Optional[str], float]:
        """Return ``(pid, exact_similarity)`` for the closest island member >= threshold."""
        n = self._count
        if n == 0 or not query_emb or len(query_emb) != self.dim:
            return None, float("-inf")

        q = np.asarray(query_emb, dtype=np.float32)
        norm_q = float(np.linalg.norm(q))
        if norm_q == 0.0:
            return None, float("-inf")
        q_unit = q / norm_q

        mat = self._unit_matrix[:n]
        chunk_rows = self._chunk_rows
        margin = threshold - 1e-4

        best_pid: Optional[str] = None
        exact_max = float("-inf")
        for start in range(0, n, chunk_rows):
            end = start + chunk_rows
            if end > n:
                end = n
            sims = mat[start:end] @ q_unit
            hits = np.flatnonzero(sims >= margin)
            if len(hits):
                for h in hits:
                    ri = start + int(h)
                    raw_vec = self._raw_refs[ri]
                    if raw_vec is None:
                        continue
                    exact_sim = _cosine_similarity_vectors(query_emb, raw_vec)
                    if exact_sim >= max(exact_max, threshold):
                        exact_max = exact_sim
                        best_pid = self._pids[ri]

        return best_pid, exact_max


class _IslandNoveltyIndex:
    """Per-island container holding contiguous indices keyed by embedding dimension."""

    __slots__ = ("_by_dim", "_known_ids", "_missing_ids")

    def __init__(self) -> None:
        self._by_dim: Dict[int, _IslandEmbeddingIndex] = {}
        self._known_ids: Set[str] = set()
        self._missing_ids: Set[str] = set()

    def upsert(self, pid: str, embedding: Optional[List[float]]) -> None:
        self._known_ids.add(pid)
        if not embedding:
            self._missing_ids.add(pid)
            for eidx in self._by_dim.values():
                eidx._remove_row(pid)
            return
        self._missing_ids.discard(pid)
        dim = len(embedding)
        emb_idx = self._by_dim.get(dim)
        if emb_idx is None:
            emb_idx = _IslandEmbeddingIndex(dim)
            self._by_dim[dim] = emb_idx
        emb_idx.upsert(pid, embedding)
        if len(self._by_dim) > 1:
            for other_dim, other_idx in self._by_dim.items():
                if other_dim != dim:
                    other_idx._remove_row(pid)

    def remove(self, pid: str) -> None:
        self._known_ids.discard(pid)
        self._missing_ids.discard(pid)
        for eidx in self._by_dim.values():
            eidx._remove_row(pid)

    def sync(self, island_ids: Set[str], programs: Dict[str, Program]) -> None:
        if island_ids == self._known_ids:
            if self._missing_ids:
                for pid in list(self._missing_ids):
                    prog = programs.get(pid)
                    if prog is not None and prog.embedding:
                        self.upsert(pid, prog.embedding)
            return
        for pid in self._known_ids - island_ids:
            self.remove(pid)
        for pid in island_ids - self._known_ids:
            prog = programs.get(pid)
            emb = prog.embedding if prog is not None else None
            if not emb:
                self.upsert(pid, None)
                if prog is not None:
                    logger.warning(f"Program {prog.id} has no embedding, skipping similarity check")
                continue
            self.upsert(pid, emb)

    def find_most_similar(
        self, query_emb: List[float], threshold: float
    ) -> Tuple[Optional[str], float]:
        idx = self._by_dim.get(len(query_emb))
        if idx is None:
            return None, float("-inf")
        return idx.find_most_similar(query_emb, threshold)


_novelty_loop: Optional[asyncio.AbstractEventLoop] = None
_novelty_loop_lock = threading.Lock()


def _run_on_novelty_loop(coroutine: Coroutine[Any, Any, Any]) -> Any:
    """Run a coroutine from sync or async code, always on the same background event loop.

    The novelty LLM keeps its async client between checks, and the client keeps connections
    that work only on the loop that opened them. asyncio.run() closes its loop every time.
    """
    global _novelty_loop
    with _novelty_loop_lock:
        if _novelty_loop is None:
            _novelty_loop = asyncio.new_event_loop()
            threading.Thread(
                target=_novelty_loop.run_forever, name="openevolve-novelty", daemon=True
            ).start()
    return asyncio.run_coroutine_threadsafe(coroutine, _novelty_loop).result()


def llm_judge_novelty(program: Program, similar_program: Program, novelty_llm: Any) -> bool:
    """Ask the novelty LLM whether ``program`` is novel relative to ``similar_program``.

    Safe to call from both sync and async contexts (a parallel worker iteration runs
    inside a live event loop). Returns True when the judge is unavailable or its
    answer cannot be parsed, so callers err on the side of admitting a candidate.
    """
    from openevolve.novelty_judge import NOVELTY_SYSTEM_MSG, NOVELTY_USER_MSG

    if novelty_llm is None:
        return True

    user_msg = NOVELTY_USER_MSG.format(
        language=program.language,
        existing_code=similar_program.code,
        proposed_code=program.code,
    )

    try:
        content: str = _run_on_novelty_loop(
            novelty_llm.generate_with_context(
                system_message=NOVELTY_SYSTEM_MSG,
                messages=[{"role": "user", "content": user_msg}],
            )
        )

        if content is None:
            logger.warning("Novelty LLM returned empty response")
            return True

        content = content.strip()

        # Parse the response
        parsed_content = content.upper().replace("NOT_NOVEL", "NOT NOVEL")
        NOVEL_i = parsed_content.find("NOVEL")
        NOT_NOVEL_i = parsed_content.find("NOT NOVEL")

        if NOVEL_i == -1 and NOT_NOVEL_i == -1:
            logger.warning(f"Unexpected novelty LLM response: {content}")
            return True  # Assume novel if we can't parse

        if NOVEL_i != -1 and NOT_NOVEL_i != -1:
            # Both found, take the one that appears first
            is_novel = NOVEL_i < NOT_NOVEL_i
        elif NOVEL_i != -1:
            is_novel = True
        else:
            is_novel = False

        return is_novel

    except Exception as e:
        logger.error(f"Error in novelty LLM check: {e}")

    return True


def evaluate_novelty(
    program: Program,
    programs: Dict[str, Program],
    island_ids,
    embedding_client,
    similarity_threshold: float,
    novelty_llm: Any,
    *,
    island_index: Optional[_IslandNoveltyIndex] = None,
) -> Tuple[bool, Optional[List[float]]]:
    """Decide whether ``program`` is novel against ``island_ids``.

    This is the exact decision rule used by :meth:`ProgramDatabase._is_novel`, but it
    operates on plain mappings so it can also run inside an evaluation worker before
    the (potentially expensive) evaluation. Returns ``(is_novel, embedding)``; the
    embedding is ``None`` when novelty checking is disabled.
    """
    if embedding_client is None or similarity_threshold <= 0.0:
        # Novelty checking disabled
        return True, None

    embd = embedding_client.get_embedding(program.code)

    if island_index is not None:
        if embd:
            max_smlty_pid, _ = island_index.find_most_similar(embd, similarity_threshold)
            if max_smlty_pid is not None and max_smlty_pid in programs:
                return llm_judge_novelty(program, programs[max_smlty_pid], novelty_llm), embd
        return True, embd

    if not embd:
        return True, embd

    # Stateless batched BLAS path when evaluating directly without a prebuilt index
    island_id_list = list(island_ids)
    if len(island_id_list) >= 32:
        dim = len(embd)
        q = np.asarray(embd, dtype=np.float32)
        norm_q = float(np.linalg.norm(q))
        if norm_q == 0.0:
            return True, embd
        q_unit = q / norm_q

        chunk_rows = max(64, _SGEMV_TARGET_CHUNK_BYTES // max(1, dim * 4))
        chunk_vecs: List[List[float]] = []
        chunk_pids: List[str] = []
        batched_best_pid: Optional[str] = None
        batched_best_sim = float("-inf")
        margin = similarity_threshold - 1e-4

        def _flush_chunk() -> None:
            nonlocal batched_best_pid, batched_best_sim
            mat = np.asarray(chunk_vecs, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1)
            valid = norms > 0.0
            if not np.any(valid):
                return
            sims = np.zeros(len(chunk_vecs), dtype=np.float32)
            if bool(valid.all()):
                sims = (mat @ q_unit) / norms
            else:
                sims[valid] = (mat[valid] @ q_unit) / norms[valid]
            hits = np.flatnonzero(sims >= margin)
            for h in hits:
                hi = int(h)
                pid_h = chunk_pids[hi]
                exact_sim = _cosine_similarity_vectors(embd, chunk_vecs[hi])
                if exact_sim >= max(batched_best_sim, similarity_threshold):
                    batched_best_sim = exact_sim
                    batched_best_pid = pid_h

        for pid in island_id_list:
            other = programs.get(pid)
            if other is None:
                continue
            other_emb = other.embedding
            if other_emb is None:
                logger.warning(f"Program {other.id} has no embedding, skipping similarity check")
                continue
            if len(other_emb) == dim:
                chunk_vecs.append(other_emb)
                chunk_pids.append(pid)
                if len(chunk_vecs) >= chunk_rows:
                    _flush_chunk()
                    chunk_vecs.clear()
                    chunk_pids.clear()
            else:
                if not other_emb:
                    continue
                similarity = _cosine_similarity_vectors(embd, other_emb)
                if similarity >= max(batched_best_sim, similarity_threshold):
                    batched_best_sim = similarity
                    batched_best_pid = pid

        if chunk_vecs:
            _flush_chunk()

        if batched_best_pid is None:
            return True, embd
        return llm_judge_novelty(program, programs[batched_best_pid], novelty_llm), embd

    max_smlty = float("-inf")
    max_smlty_pid = None

    for pid in island_id_list:
        other = programs.get(pid)
        if other is None:
            continue

        if other.embedding is None:
            logger.warning(f"Program {other.id} has no embedding, skipping similarity check")
            continue

        similarity = _cosine_similarity_vectors(embd, other.embedding)

        if similarity >= max(max_smlty, similarity_threshold):
            max_smlty = similarity
            max_smlty_pid = pid

    if max_smlty_pid is None:
        # No similar programs found, consider it novel
        return True, embd

    return llm_judge_novelty(program, programs[max_smlty_pid], novelty_llm), embd


class ProgramDatabase:
    """
    Database for storing and sampling programs during evolution

    The database implements a combination of MAP-Elites algorithm and
    island-based population model to maintain diversity during evolution.
    It also tracks the absolute best program separately to ensure it's never lost.
    """

    # Bound on _code_shape_cache. A class attribute rather than an instance one so it
    # is available to _fast_code_diversity from inside __init__ itself.
    _CODE_SHAPE_CACHE_SIZE = 2048

    def __init__(
        self, config: DatabaseConfig, population_strategy: Optional[PopulationStrategy] = None
    ):
        self.config = config
        self.population_strategy = population_strategy

        # Opt-in epsilon-lexicase parent selection with an isolated RNG.
        # Built before load() so a checkpoint can restore its RNG state.
        self._lexicase_selector: Optional[EpsilonLexicaseSelector] = (
            EpsilonLexicaseSelector(config.lexicase_selection, config.random_seed)
            if getattr(config, "lexicase_selection", None) is not None
            else None
        )

        # Bound before anything else in __init__: load() below reaches
        # log_island_status() -> get_island_stats() -> _calculate_island_diversity()
        # -> _fast_code_diversity(), which needs this cache.
        self._code_shape_cache: Dict[str, Tuple[int, int, frozenset]] = {}

        # In-memory program storage
        self.programs: Dict[str, Program] = {}

        # Per-island feature grids for MAP-Elites
        self.island_feature_maps: List[Dict[str, str]] = [{} for _ in range(config.num_islands)]

        # Handle both int and dict types for feature_bins
        if isinstance(config.feature_bins, int):
            if config.feature_dimensions:
                self.feature_bins = max(
                    config.feature_bins,
                    int(pow(config.archive_size, 1 / len(config.feature_dimensions)) + 0.99),
                )
            else:
                self.feature_bins = max(1, config.feature_bins)
        else:
            # If dict, keep as is (we'll use feature_bins_per_dim instead)
            self.feature_bins = 10  # Default fallback for backward compatibility

        # Island populations
        self.islands: List[Set[str]] = [set() for _ in range(config.num_islands)]
        self._island_novelty_indices: Dict[int, _IslandNoveltyIndex] = {}

        # Island management attributes
        self.current_island: int = 0
        self.island_generations: List[int] = [0] * config.num_islands
        self.last_migration_generation: int = 0
        self.migration_interval: int = getattr(config, "migration_interval", 10)  # Default to 10
        self.migration_rate: float = getattr(config, "migration_rate", 0.1)  # Default to 0.1

        # Archive of elite programs
        self.archive: Set[str] = set()

        # Track the absolute best program separately
        self.best_program_id: Optional[str] = None

        # Track best program per island for proper island-based evolution
        self.island_best_programs: List[Optional[str]] = [None] * config.num_islands

        # Track the last iteration number (for resuming)
        self.last_iteration: int = 0
        self.token_usage = dict.fromkeys(
            ("prompt_tokens", "completion_tokens", "total_tokens", "calls"), 0
        )
        self.legacy_token_usage = False
        # Part of `token_usage` by USAGE_SOURCES. The rest is usage no call site tagged,
        # including usage restored from a checkpoint saved before the split.
        self.token_usage_by_source = {
            source: dict.fromkeys(self.token_usage, 0) for source in USAGE_SOURCES
        }

        # Initialize before loading so restored MAP-Elites scales are retained.
        self.feature_stats: Dict[str, Dict[str, Union[float, float, List[float]]]] = {}

        # Load database from disk if path is provided
        if config.db_path and os.path.exists(config.db_path):
            self.load(config.db_path)

        # Prompt log
        self.prompts_by_program: Dict[str, Dict[str, Dict[str, str]]] = None

        # Set random seed for reproducible sampling if specified
        if config.random_seed is not None:
            import random

            random.seed(config.random_seed)
            logger.debug(f"Database: Set random seed to {config.random_seed}")

        # Diversity caching infrastructure
        self.diversity_cache: Dict[int, Dict[str, Union[float, float]]] = (
            {}
        )  # hash -> {"value": float, "timestamp": float}
        self.diversity_cache_size: int = 1000  # LRU cache size
        self.diversity_reference_set: List[str] = (
            []
        )  # Reference program codes for consistent diversity
        self.diversity_reference_size: int = getattr(config, "diversity_reference_size", 20)

        # Feature scaling infrastructure
        self.feature_scaling_method: str = "minmax"  # Options: minmax, zscore, percentile

        # Per-dimension bins support
        if hasattr(config, "feature_bins") and isinstance(config.feature_bins, dict):
            self.feature_bins_per_dim = config.feature_bins
        else:
            # Backward compatibility - use same bins for all dimensions
            self.feature_bins_per_dim = {
                dim: self.feature_bins for dim in config.feature_dimensions
            }

        logger.info(f"Initialized program database with {len(self.programs)} programs")

        # Novelty judge setup
        from openevolve.embedding import EmbeddingClient

        self.novelty_llm = config.novelty_llm
        self.embedding_client = (
            EmbeddingClient(config.embedding_model, config.embedding_api_base)
            if config.embedding_model
            else None
        )
        self.similarity_threshold = config.similarity_threshold

    @staticmethod
    def _program_state(program: Program) -> ProgramState:
        return ProgramState(
            id=program.id,
            code=program.code,
            metrics=MappingProxyType(copy.deepcopy(program.metrics)),
            generation=program.generation,
            parent_id=program.parent_id,
            metadata=MappingProxyType(copy.deepcopy(program.metadata)),
        )

    def _population_snapshot(self) -> PopulationSnapshot:
        """Detach strategy input from mutable database collections."""
        return PopulationSnapshot(
            programs=MappingProxyType(
                {pid: self._program_state(program) for pid, program in self.programs.items()}
            ),
            islands=tuple(frozenset(island) for island in self.islands),
            feature_maps=tuple(MappingProxyType(dict(grid)) for grid in self.island_feature_maps),
            archive=frozenset(self.archive),
            best_program_id=self.best_program_id,
            population_limit=self.config.population_size,
            archive_limit=self.config.archive_size,
            feature_dimensions=tuple(self.config.feature_dimensions),
            generations=tuple(self.island_generations),
            last_migration_generation=self.last_migration_generation,
            migration_interval=self.migration_interval,
            migration_rate=self.migration_rate,
            last_iteration=self.last_iteration,
        )

    def add(
        self, program: Program, iteration: int = None, target_island: Optional[int] = None
    ) -> Optional[str]:
        """
        Add a program to the database

        Args:
            program: Program to add
            iteration: Current iteration (defaults to last_iteration)
            target_island: Specific island to add to (auto-detects parent's island if None)

        Returns:
            Program ID, or None when the admission strategy or the novelty check
            rejects the candidate
        """
        if self.population_strategy is None or not any(
            (
                self.population_strategy.replace_cell,
                self.population_strategy.archive,
                self.population_strategy.evict,
            )
        ):
            return self._add(program, iteration, target_island)

        # Strategy decisions can fail after provisional writes. Keep the mutable
        # population state atomic without copying Program objects or the LLM client.
        before = (
            self.programs.copy(),
            [island.copy() for island in self.islands],
            [grid.copy() for grid in self.island_feature_maps],
            self.archive.copy(),
            self.best_program_id,
            self.island_best_programs.copy(),
            self.last_iteration,
            copy.deepcopy(self.feature_stats),
            copy.deepcopy(self.diversity_cache),
            self.diversity_reference_set.copy(),
            program.iteration_found,
            program.embedding,
            copy.deepcopy(program.metadata),
        )
        try:
            return self._add(program, iteration, target_island)
        except Exception:
            (
                self.programs,
                self.islands,
                self.island_feature_maps,
                self.archive,
                self.best_program_id,
                self.island_best_programs,
                self.last_iteration,
                self.feature_stats,
                self.diversity_cache,
                self.diversity_reference_set,
                program.iteration_found,
                program.embedding,
                metadata,
            ) = before
            program.metadata.clear()
            program.metadata.update(metadata)
            raise

    def _add(
        self, program: Program, iteration: int = None, target_island: Optional[int] = None
    ) -> Optional[str]:
        # Determine target island
        # If target_island is not specified and program has a parent, inherit parent's island
        if target_island is None and program.parent_id:
            parent = self.programs.get(program.parent_id)
            if parent and "island" in parent.metadata:
                # Child inherits parent's island to maintain island isolation
                island_idx = parent.metadata["island"]
                logger.debug(
                    f"Program {program.id} inheriting island {island_idx} from parent {program.parent_id}"
                )
            else:
                # Parent not found or has no island, use current_island
                island_idx = self.current_island
                if parent:
                    logger.warning(
                        f"Parent {program.parent_id} has no island metadata, using current_island {island_idx}"
                    )
                else:
                    logger.warning(
                        f"Parent {program.parent_id} not found, using current_island {island_idx}"
                    )
        elif target_island is not None:
            # Explicit target island specified (e.g., for migrants)
            island_idx = target_island
        else:
            # No parent and no target specified, use current island
            island_idx = self.current_island

        island_idx = island_idx % len(self.islands)  # Ensure valid island

        if self.population_strategy and self.population_strategy.admit:
            snapshot = self._population_snapshot()
            candidate = self._program_state(program)
            with _strategy_boundary():
                decision = self.population_strategy.admit(snapshot, candidate, island_idx)
                if type(decision) is not bool:
                    raise ValueError("population_strategy.admit must return bool")
                if not decision and not self.programs:
                    raise ValueError("population_strategy.admit cannot reject the initial program")
            if not decision:
                if iteration is not None:
                    self.last_iteration = max(self.last_iteration, iteration)
                return None

        # Store the program before novelty checks, which look it up by ID.
        if iteration is not None:
            program.iteration_found = iteration
            self.last_iteration = max(self.last_iteration, iteration)
        previous_entry = self.programs.get(program.id)
        self.programs[program.id] = program

        # Novelty check before adding. A worker that screens candidates before the
        # expensive evaluation marks them ``_novelty_prechecked`` (and already stores
        # the embedding), so skip the duplicate embedding/LLM judge here.
        if not program.metadata.get("_novelty_prechecked") and not self._is_novel(
            program.id, island_idx
        ):
            logger.debug(
                f"Program {program.id} failed in novelty check and won't be added in the island {island_idx}"
            )
            # Undo the provisional store so the rejected program cannot be sampled,
            # counted against the population limit, or saved to checkpoints.
            if previous_entry is None:
                del self.programs[program.id]
            else:
                self.programs[program.id] = previous_entry
            return None

        # Calculate feature coordinates for MAP-Elites (after the novelty check so
        # rejected programs do not widen the feature scaling ranges)
        feature_coords = self._calculate_feature_coords(program)

        # Add to island-specific feature map (replacing existing if better)
        feature_key = self._feature_coords_to_key(feature_coords)
        island_feature_map = self.island_feature_maps[island_idx]
        should_replace = feature_key not in island_feature_map

        if not should_replace:
            # Check if the existing program still exists before comparing
            existing_program_id = island_feature_map[feature_key]
            if existing_program_id not in self.programs:
                # Stale reference, replace it
                should_replace = True
                logger.debug(
                    f"Replacing stale program reference {existing_program_id} in island {island_idx} feature map"
                )
            else:
                # Program exists, compare fitness
                if self.population_strategy and self.population_strategy.replace_cell:
                    snapshot = self._population_snapshot()
                    candidate = self._program_state(program)
                    incumbent = self._program_state(self.programs[existing_program_id])
                    with _strategy_boundary():
                        should_replace = self.population_strategy.replace_cell(
                            snapshot, candidate, incumbent, island_idx
                        )
                        if type(should_replace) is not bool:
                            raise ValueError("population_strategy.replace_cell must return bool")
                else:
                    should_replace = self._is_better(program, self.programs[existing_program_id])

        # Track a program that gets displaced from its cell so we can remove it
        # from the population if it ends up orphaned (owning no cell, in no island).
        replaced_program_id = None

        if should_replace:
            # Log significant MAP-Elites events
            coords_dict = {
                self.config.feature_dimensions[i]: feature_coords[i]
                for i in range(len(feature_coords))
            }

            if feature_key not in island_feature_map:
                # New cell occupation in this island
                logger.info(
                    "New MAP-Elites cell occupied in island %d: %s", island_idx, coords_dict
                )
                # Check coverage milestone for this island
                total_possible_cells = self.feature_bins ** len(self.config.feature_dimensions)
                island_coverage = (len(island_feature_map) + 1) / total_possible_cells
                if island_coverage in [0.1, 0.25, 0.5, 0.75, 0.9]:
                    logger.info(
                        "Island %d MAP-Elites coverage reached %.1f%% (%d/%d cells)",
                        island_idx,
                        island_coverage * 100,
                        len(island_feature_map) + 1,
                        total_possible_cells,
                    )
            else:
                # Cell replacement - existing program being replaced in this island
                existing_program_id = island_feature_map[feature_key]
                if existing_program_id in self.programs:
                    existing_program = self.programs[existing_program_id]
                    new_fitness = get_fitness_score(program.metrics, self.config.feature_dimensions)
                    existing_fitness = get_fitness_score(
                        existing_program.metrics, self.config.feature_dimensions
                    )
                    logger.info(
                        "Island %d MAP-Elites cell replaced: %s (fitness: %.3f -> %.3f)",
                        island_idx,
                        coords_dict,
                        existing_fitness,
                        new_fitness,
                    )

                    # use MAP-Elites to manage archive
                    if existing_program_id in self.archive and not (
                        self.population_strategy and self.population_strategy.archive
                    ):
                        self.archive.discard(existing_program_id)
                        self.archive.add(program.id)

                # Remove replaced program from island set to keep it consistent with feature map
                # This prevents accumulation of stale/replaced programs in the island
                self.islands[island_idx].discard(existing_program_id)
                novelty_index = self._island_novelty_indices.get(island_idx)
                if novelty_index is not None:
                    novelty_index.remove(existing_program_id)
                replaced_program_id = existing_program_id

            island_feature_map[feature_key] = program.id

        # Add to island
        self.islands[island_idx].add(program.id)
        novelty_index = self._island_novelty_indices.get(island_idx)
        if novelty_index is not None:
            novelty_index.upsert(program.id, program.embedding)

        # Track which island this program belongs to
        program.metadata["island"] = island_idx

        # Update archive
        self._update_archive(program)

        # Track the best before removing a displaced cell owner.
        self._update_best_program(program)
        self._update_island_best_program(program, island_idx)

        # Remove displaced non-best programs that no longer own a cell or island.
        if replaced_program_id is not None and replaced_program_id != program.id:
            self._remove_program_if_orphaned(replaced_program_id)

        # The just-added program is protected while enforcing the population cap.
        self._enforce_population_limit(exclude_program_id=program.id)

        # Save to disk if configured
        if self.config.db_path:
            self._save_program(program)

        logger.debug(f"Added program {program.id} to island {island_idx}")

        return program.id

    def get(self, program_id: str) -> Optional[Program]:
        """
        Get a program by ID

        Args:
            program_id: Program ID

        Returns:
            Program or None if not found
        """
        return self.programs.get(program_id)

    def sample(
        self, num_inspirations: Optional[int] = None, _skip_opt_in: bool = False
    ) -> Tuple[Program, List[Program]]:
        """
        Sample a program and inspirations for the next evolution step

        Args:
            num_inspirations: Number of inspiration programs to sample (defaults to 5 for backward compatibility)
            _skip_opt_in: Internal flag for the empty-island fallback so custom
                parent selection never reaches across islands; default draws
                are identical either way when no custom selection is active.

        Returns:
            Tuple of (parent_program, inspiration_programs)
        """
        # Select parent program
        parent = self._sample_parent(skip_opt_in=_skip_opt_in)

        # Select inspirations
        if num_inspirations is None:
            num_inspirations = 5  # Default for backward compatibility
        inspirations = self._sample_inspirations(parent, n=num_inspirations)

        logger.debug(f"Sampled parent {parent.id} and {len(inspirations)} inspirations")
        return parent, inspirations

    def sample_from_island(
        self, island_id: int, num_inspirations: Optional[int] = None
    ) -> Tuple[Program, List[Program]]:
        """
        Sample a program and inspirations from a specific island without modifying current_island

        This method is thread-safe and doesn't modify shared state, avoiding race conditions
        when multiple workers sample from different islands concurrently.

        Uses the same exploration/exploitation/random strategy as sample() to ensure
        consistent behavior between single-process and parallel execution modes.

        Args:
            island_id: The island to sample from
            num_inspirations: Number of inspiration programs to sample (defaults to 5)

        Returns:
            Tuple of (parent_program, inspiration_programs)
        """
        # Ensure valid island ID
        island_id = island_id % len(self.islands)

        # Get programs from the specific island
        island_programs = list(self.islands[island_id])

        # Explicit fallback convention: when the requested island has no usable
        # programs (empty, or every reference is stale), fall back to the
        # default global sampling rules WITHOUT custom parent selection, so a
        # hook or the lexicase selector never picks from a different island.
        # With no custom selection active this is exactly the legacy path.
        custom_active = bool(
            (self.population_strategy and self.population_strategy.select_parent)
            or self._lexicase_selector is not None
        )
        if not island_programs or (
            custom_active and not any(pid in self.programs for pid in island_programs)
        ):
            logger.debug(
                f"Island {island_id} has no valid programs, falling back to default sampling"
            )
            return self.sample(num_inspirations, _skip_opt_in=True)

        # Opt-in parent selection (strategy hook or epsilon-lexicase) replaces
        # the exploration/exploitation/random draw; default path is untouched.
        parent = self._opt_in_parent(island_id)
        if parent is not None:
            sampling_mode = "custom"
            rand_val = None
        else:
            # Use exploration_ratio and exploitation_ratio to decide sampling strategy
            # This matches the logic in _sample_parent() for consistent behavior
            rand_val = random.random()

            if rand_val < self.config.exploration_ratio:
                # EXPLORATION: Sample randomly from island (diverse sampling)
                parent = self._sample_from_island_random(island_id)
                sampling_mode = "exploration"
            elif rand_val < self.config.exploration_ratio + self.config.exploitation_ratio:
                # EXPLOITATION: Sample from archive (elite programs)
                parent = self._sample_from_archive_for_island(island_id)
                sampling_mode = "exploitation"
            else:
                # WEIGHTED: Use fitness-weighted sampling (remaining probability)
                parent = self._sample_from_island_weighted(island_id)
                sampling_mode = "weighted"

        # Select inspirations using the same elite/diversity-aware strategy as sample().
        # Pass the requested island explicitly so parallel workers remain isolated even
        # if an archive fallback returns a parent whose metadata points elsewhere.
        if num_inspirations is None:
            num_inspirations = 5  # Default for backward compatibility

        inspirations = self._sample_inspirations(parent, n=num_inspirations, island_id=island_id)

        logger.debug(
            f"Sampled parent {parent.id} and {len(inspirations)} inspirations from island {island_id} "
            f"(mode: {sampling_mode}"
            + (f", rand_val: {rand_val:.3f})" if rand_val is not None else ")")
        )
        return parent, inspirations

    def get_best_program(self, metric: Optional[str] = None) -> Optional[Program]:
        """
        Get the best program based on a metric

        Args:
            metric: Defaults to fitness. An explicit metric excludes programs missing
                that key. "combined_score" still prioritizes valid, finite evaluations.
                Other metrics are ranked by their raw values.

        Returns:
            Best program or None if database is empty
        """
        if not self.programs:
            return None

        # If no specific metric and we have a tracked best program, return it
        if metric is None and self.best_program_id:
            if self.best_program_id in self.programs:
                logger.debug(f"Using tracked best program: {self.best_program_id}")
                return self.programs[self.best_program_id]
            else:
                logger.warning(
                    f"Tracked best program {self.best_program_id} no longer exists, will recalculate"
                )
                self.best_program_id = None

        if metric:
            matching = [p for p in self.programs.values() if metric in p.metrics]
            best_program = (
                max(matching, key=lambda p: self._metric_rank_key(p, metric)) if matching else None
            )
            if best_program is not None:
                logger.debug(f"Found best program by metric '{metric}': {best_program.id}")
        else:
            # Rank by fitness (excluding feature dimensions) while keeping valid
            # negative-score solutions ahead of failed/timed-out evaluations.
            best_program = max(self.programs.values(), key=self._program_rank_key)
            logger.debug(f"Found best program by fitness score: {best_program.id}")

        # Update the best program tracking if we found a better program
        if (
            not metric
            and best_program is not None
            and (self.best_program_id is None or best_program.id != self.best_program_id)
        ):
            old_id = self.best_program_id
            self.best_program_id = best_program.id
            logger.info(f"Updated best program tracking from {old_id} to {self.best_program_id}")

            # Also log the scores to help understand the update
            if (
                old_id
                and old_id in self.programs
                and "combined_score" in self.programs[old_id].metrics
                and "combined_score" in self.programs[self.best_program_id].metrics
            ):
                old_score = self.programs[old_id].metrics["combined_score"]
                new_score = self.programs[self.best_program_id].metrics["combined_score"]
                logger.info(
                    f"Score change: {old_score:.4f} → {new_score:.4f} ({new_score-old_score:+.4f})"
                )

        return best_program

    def get_top_programs(
        self, n: int = 10, metric: Optional[str] = None, island_idx: Optional[int] = None
    ) -> List[Program]:
        """
        Get the top N programs based on a metric

        Args:
            n: Number of programs to return
            metric: Defaults to fitness. An explicit metric excludes programs missing
                that key. "combined_score" still prioritizes valid, finite evaluations.
                Other metrics are ranked by their raw values.
            island_idx: If specified, only return programs from this island

        Returns:
            List of top programs
        """
        # Validate island_idx parameter
        if island_idx is not None and (island_idx < 0 or island_idx >= len(self.islands)):
            raise IndexError(f"Island index {island_idx} is out of range (0-{len(self.islands)-1})")

        if not self.programs or n <= 0:
            return []

        # Get candidate programs
        if island_idx is not None:
            # Island-specific query
            candidates = [
                self.programs[pid] for pid in self.islands[island_idx] if pid in self.programs
            ]
        else:
            # Global query
            candidates = list(self.programs.values())

        if not candidates:
            return []

        if metric:
            matching = [p for p in candidates if metric in p.metrics]
            if not matching:
                return []
            if n >= len(matching):
                return sorted(
                    matching,
                    key=lambda p: self._metric_rank_key(p, metric),
                    reverse=True,
                )
            return heapq.nlargest(
                n,
                matching,
                key=lambda p: self._metric_rank_key(p, metric),
            )

        # Sort by combined_score if available, otherwise by average of non-feature
        # numeric metrics, keeping valid negative-score solutions ahead of failures.
        if n >= len(candidates):
            return sorted(
                candidates,
                key=self._program_rank_key,
                reverse=True,
            )
        return heapq.nlargest(
            n,
            candidates,
            key=self._program_rank_key,
        )

    def save(self, path: Optional[str] = None, iteration: int = 0) -> None:
        """
        Save the database to disk

        Args:
            path: Path to save to (uses config.db_path if None)
            iteration: Current iteration number
        """
        save_path = path or self.config.db_path
        if not save_path:
            logger.warning("No database path specified, skipping save")
            return

        # Perform artifact cleanup before saving
        self._cleanup_old_artifacts(save_path)

        # create directory if it doesn't exist
        os.makedirs(save_path, exist_ok=True)

        # Create the programs directory once rather than once per program
        programs_dir = os.path.join(save_path, "programs")
        if self.programs:
            os.makedirs(programs_dir, exist_ok=True)

        # Neither of these can change while the loop runs
        prompts_by_program = self.prompts_by_program
        log_prompts = self.config.log_prompts and bool(prompts_by_program)

        # Save each program
        for program in self.programs.values():
            prompts = prompts_by_program.get(program.id) if log_prompts else None
            self._save_program(program, save_path, prompts=prompts, programs_dir=programs_dir)

        # Save metadata
        metadata = {
            "island_feature_maps": self.island_feature_maps,
            "islands": [list(island) for island in self.islands],
            "archive": list(self.archive),
            "best_program_id": self.best_program_id,
            "island_best_programs": self.island_best_programs,
            "last_iteration": iteration or self.last_iteration,
            "token_usage": self.token_usage,
            "token_usage_by_source": self.token_usage_by_source,
            "current_island": self.current_island,
            "island_generations": self.island_generations,
            "last_migration_generation": self.last_migration_generation,
            "feature_stats": self._serialize_feature_stats(),
        }
        if self._lexicase_selector is not None:
            metadata["lexicase_rng_state"] = self._lexicase_selector.get_state()

        with open(os.path.join(save_path, "metadata.json"), "w") as f:
            f.write(json.dumps(metadata))

        logger.info(f"Saved database with {len(self.programs)} programs to {save_path}")

    def load(self, path: str) -> None:
        """
        Load the database from disk

        Args:
            path: Path to load from
        """
        if not os.path.exists(path):
            logger.warning(f"Database path {path} does not exist, skipping load")
            return

        # Load metadata first
        metadata_path = os.path.join(path, "metadata.json")
        saved_islands = []
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)

            self.legacy_token_usage = "token_usage" not in metadata
            usage = metadata.get("token_usage", dict.fromkeys(self.token_usage, 0))
            if not isinstance(usage, dict) or any(
                type(usage.get(key)) is not int or usage[key] < 0 for key in self.token_usage
            ):
                raise ValueError(
                    "Invalid checkpoint token_usage: expected non-negative integer counters"
                )
            self.token_usage = {key: usage[key] for key in self.token_usage}

            by_source = metadata.get("token_usage_by_source", {})
            restored = {}
            for source in USAGE_SOURCES:
                part = (
                    by_source.get(source, dict.fromkeys(self.token_usage, 0))
                    if isinstance(by_source, dict)
                    else None
                )
                if not isinstance(part, dict) or any(
                    type(part.get(key)) is not int or part[key] < 0 for key in self.token_usage
                ):
                    raise ValueError(
                        "Invalid checkpoint token_usage_by_source: "
                        "expected non-negative integer counters"
                    )
                restored[source] = {key: part[key] for key in self.token_usage}
            self.token_usage_by_source = restored

            self.island_feature_maps = metadata.get(
                "island_feature_maps", [{} for _ in range(self.config.num_islands)]
            )
            saved_islands = metadata.get("islands", [])
            self.archive = set(metadata.get("archive", []))
            self.best_program_id = metadata.get("best_program_id")
            self.island_best_programs = metadata.get(
                "island_best_programs", [None] * len(saved_islands)
            )
            self.last_iteration = metadata.get("last_iteration", 0)
            self.current_island = metadata.get("current_island", 0)
            self.island_generations = metadata.get("island_generations", [0] * len(saved_islands))
            self.last_migration_generation = metadata.get("last_migration_generation", 0)

            # Load feature_stats for MAP-Elites grid stability
            self.feature_stats = self._deserialize_feature_stats(metadata.get("feature_stats", {}))

            # Continue the lexicase selection sequence from the checkpoint.
            # Checkpoints saved before this feature (or with lexicase disabled)
            # carry no state; the selector then starts from its configured seed.
            if self._lexicase_selector is not None and "lexicase_rng_state" in metadata:
                try:
                    self._lexicase_selector.set_state(metadata["lexicase_rng_state"])
                except (TypeError, ValueError, IndexError) as e:
                    raise ValueError(f"Invalid checkpoint lexicase_rng_state: {e}") from e

            logger.info(f"Loaded database metadata with last_iteration={self.last_iteration}")
            if self.feature_stats:
                logger.info(f"Loaded feature_stats for {len(self.feature_stats)} dimensions")

        # Load programs
        programs_dir = os.path.join(path, "programs")
        if os.path.exists(programs_dir):
            for program_file in os.listdir(programs_dir):
                if program_file.endswith(".json"):
                    program_path = os.path.join(programs_dir, program_file)
                    try:
                        with open(program_path, "r") as f:
                            program_data = json.load(f)

                        program = Program.from_dict(program_data)
                        self.programs[program.id] = program
                    except Exception as e:
                        logger.warning(f"Error loading program {program_file}: {str(e)}")

        # Reconstruct island assignments from metadata
        self._reconstruct_islands(saved_islands)

        logger.info(f"Loaded database with {len(self.programs)} programs from {path}")

        # Log the reconstructed island status
        self.log_island_status()

    def _reconstruct_islands(self, saved_islands: List[List[str]]) -> None:
        """
        Reconstruct island assignments from saved metadata

        Args:
            saved_islands: List of island program ID lists from metadata
        """
        # Initialize empty islands
        num_islands = max(len(saved_islands), self.config.num_islands)
        self.islands = [set() for _ in range(num_islands)]
        self._island_novelty_indices.clear()

        # Retain saved cells and initialize maps for any newly configured islands.
        self.island_feature_maps.extend(
            {} for _ in range(num_islands - len(self.island_feature_maps))
        )

        # Keep the migration clock and elites of existing islands. Match the
        # reconstructed population size before checking for stale elite IDs.
        del self.island_generations[num_islands:]
        del self.island_best_programs[num_islands:]
        self.island_generations.extend([0] * (num_islands - len(self.island_generations)))
        self.island_best_programs.extend([None] * (num_islands - len(self.island_best_programs)))

        missing_programs = []
        restored_programs = 0

        # Restore island assignments
        for island_idx, program_ids in enumerate(saved_islands):
            if island_idx >= len(self.islands):
                continue

            for program_id in program_ids:
                if program_id in self.programs:
                    # Program exists, add to island
                    self.islands[island_idx].add(program_id)
                    # Set island metadata on the program
                    self.programs[program_id].metadata["island"] = island_idx
                    restored_programs += 1
                else:
                    # Program missing, track it
                    missing_programs.append((island_idx, program_id))

        # Clean up archive - remove missing programs
        original_archive_size = len(self.archive)
        self.archive = {pid for pid in self.archive if pid in self.programs}

        # Clean up island_feature_maps - remove missing programs
        feature_keys_to_remove = []
        for island_idx, island_map in enumerate(self.island_feature_maps):
            island_keys_to_remove = []
            for key, program_id in island_map.items():
                if program_id not in self.programs:
                    island_keys_to_remove.append(key)
                    feature_keys_to_remove.append((island_idx, key))
            for key in island_keys_to_remove:
                del island_map[key]

        # Clean up island best programs - remove stale references
        self._cleanup_stale_island_bests()

        # Check best program
        if self.best_program_id is not None and (
            not isinstance(self.best_program_id, Hashable)
            or self.best_program_id not in self.programs
        ):
            logger.warning(f"Best program {self.best_program_id} not found, will recalculate")
            self.best_program_id = None

        # Log reconstruction results
        if missing_programs:
            logger.warning(
                f"Found {len(missing_programs)} missing programs during island reconstruction:"
            )
            for island_idx, program_id in missing_programs[:5]:  # Show first 5
                logger.warning(f"  Island {island_idx}: {program_id}")
            if len(missing_programs) > 5:
                logger.warning(f"  ... and {len(missing_programs) - 5} more")

        if original_archive_size > len(self.archive):
            logger.info(
                f"Removed {original_archive_size - len(self.archive)} missing programs from archive"
            )

        if feature_keys_to_remove:
            logger.info(
                f"Removed {len(feature_keys_to_remove)} missing programs from island feature maps"
            )

        logger.info(f"Reconstructed islands: restored {restored_programs} programs to islands")

        # If we have programs but no island assignments, distribute them
        if self.programs and sum(len(island) for island in self.islands) == 0:
            logger.info("No island assignments found, distributing programs across islands")
            self._distribute_programs_to_islands()

        # Without saved best IDs, the next add would treat its candidate as the
        # first program. Rebuild missing IDs after island membership is known.
        if self.programs and self.best_program_id is None:
            self.best_program_id = max(self.programs.values(), key=self._program_rank_key).id
        for i, island in enumerate(self.islands):
            if island and self.island_best_programs[i] is None:
                members = (self.programs[pid] for pid in island)
                self.island_best_programs[i] = max(members, key=self._program_rank_key).id

    def _distribute_programs_to_islands(self) -> None:
        """
        Distribute loaded programs across islands when no island metadata exists
        """
        program_ids = list(self.programs.keys())

        # Distribute programs round-robin across islands
        for i, program_id in enumerate(program_ids):
            island_idx = i % len(self.islands)
            self.islands[island_idx].add(program_id)
            self.programs[program_id].metadata["island"] = island_idx

        logger.info(f"Distributed {len(program_ids)} programs across {len(self.islands)} islands")

    def _save_program(
        self,
        program: Program,
        base_path: Optional[str] = None,
        prompts: Optional[Dict[str, Dict[str, str]]] = None,
        programs_dir: Optional[str] = None,
    ) -> None:
        """
        Save a program to disk

        Args:
            program: Program to save
            base_path: Base path to save to (uses config.db_path if None)
            prompts: Optional prompts to save with the program, in the format {template_key: { 'system': str, 'user': str }}
            programs_dir: Directory to write into, already created by the caller.
                save() passes this so the directory is not re-created once per
                program. When omitted the directory is derived and created here,
                which is what the single-program call site in add() relies on.
        """
        if programs_dir is None:
            save_path = base_path or self.config.db_path
            if not save_path:
                return

            # Create programs directory if it doesn't exist
            programs_dir = os.path.join(save_path, "programs")
            os.makedirs(programs_dir, exist_ok=True)

        # Save program
        program_dict = program.to_dict()
        if prompts:
            program_dict["prompts"] = prompts
        program_path = os.path.join(programs_dir, f"{program.id}.json")

        with open(program_path, "w") as f:
            f.write(json.dumps(program_dict))

    def _calculate_feature_coords(self, program: Program) -> List[int]:
        """
        Calculate feature coordinates for the MAP-Elites grid

        Args:
            program: Program to calculate features for

        Returns:
            List of feature coordinates
        """
        coords = []

        for dim in self.config.feature_dimensions:
            # PRIORITY 1: Check if this is a custom metric from the evaluator
            # This allows users to override built-in features with their own implementations
            if dim in program.metrics:
                # Use custom metric from evaluator
                score = program.metrics[dim]
                # Update stats and scale
                self._update_feature_stats(dim, score)
                scaled_value = self._scale_feature_value(dim, score)
                num_bins = self.feature_bins_per_dim.get(dim, self.feature_bins)
                bin_idx = int(scaled_value * num_bins)
                bin_idx = max(0, min(num_bins - 1, bin_idx))
                coords.append(bin_idx)
            # PRIORITY 2: Fall back to built-in features if not in metrics
            elif dim == "complexity":
                # Use code length as complexity measure
                complexity = len(program.code)
                bin_idx = self._calculate_complexity_bin(complexity)
                coords.append(bin_idx)
            elif dim == "diversity":
                # Use cached diversity calculation with reference set
                if len(self.programs) < 2:
                    bin_idx = 0
                else:
                    diversity = self._get_cached_diversity(program)
                    bin_idx = self._calculate_diversity_bin(diversity)
                coords.append(bin_idx)
            elif dim == "score":
                # Use average of numeric metrics
                if not program.metrics:
                    bin_idx = 0
                else:
                    # Use fitness score for "score" dimension (consistent with rest of system)
                    avg_score = get_fitness_score(program.metrics, self.config.feature_dimensions)
                    # Update stats and scale
                    self._update_feature_stats("score", avg_score)
                    scaled_value = self._scale_feature_value("score", avg_score)
                    num_bins = self.feature_bins_per_dim.get("score", self.feature_bins)
                    bin_idx = int(scaled_value * num_bins)
                    bin_idx = max(0, min(num_bins - 1, bin_idx))
                coords.append(bin_idx)
            else:
                # Feature not found - this is an error
                raise ValueError(
                    f"Feature dimension '{dim}' specified in config but not found in program metrics. "
                    f"Available metrics: {list(program.metrics.keys())}. "
                    f"Built-in features: 'complexity', 'diversity', 'score'. "
                    f"Either remove '{dim}' from feature_dimensions or ensure your evaluator returns it."
                )
        # Only log coordinates at debug level for troubleshooting
        logger.debug(
            "MAP-Elites coords: %s",
            str({self.config.feature_dimensions[i]: coords[i] for i in range(len(coords))}),
        )
        return coords

    def _calculate_complexity_bin(self, complexity: int) -> int:
        """
        Calculate the bin index for a given complexity value using feature scaling.

        Args:
            complexity: The complexity value (code length)

        Returns:
            Bin index in range [0, self.feature_bins - 1]
        """
        # Update feature statistics
        self._update_feature_stats("complexity", float(complexity))

        # Scale the value using configured method
        scaled_value = self._scale_feature_value("complexity", float(complexity))

        # Get number of bins for this dimension
        num_bins = self.feature_bins_per_dim.get("complexity", self.feature_bins)

        # Convert to bin index
        bin_idx = int(scaled_value * num_bins)

        # Ensure bin index is within valid range
        bin_idx = max(0, min(num_bins - 1, bin_idx))

        return bin_idx

    def _calculate_diversity_bin(self, diversity: float) -> int:
        """
        Calculate the bin index for a given diversity value using feature scaling.

        Args:
            diversity: The average fast code diversity to other programs

        Returns:
            Bin index in range [0, self.feature_bins - 1]
        """
        # Update feature statistics
        self._update_feature_stats("diversity", diversity)

        # Scale the value using configured method
        scaled_value = self._scale_feature_value("diversity", diversity)

        # Get number of bins for this dimension
        num_bins = self.feature_bins_per_dim.get("diversity", self.feature_bins)

        # Convert to bin index
        bin_idx = int(scaled_value * num_bins)

        # Ensure bin index is within valid range
        bin_idx = max(0, min(num_bins - 1, bin_idx))

        return bin_idx

    def _feature_coords_to_key(self, coords: List[int]) -> str:
        """
        Convert feature coordinates to a string key

        Args:
            coords: Feature coordinates

        Returns:
            String key
        """
        return "-".join(str(c) for c in coords)

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        return _cosine_similarity_vectors(vec1, vec2)

    def _llm_judge_novelty(self, program: Program, similar_program: Program) -> bool:
        """Use the novelty LLM to judge whether ``program`` is novel."""
        return llm_judge_novelty(program, similar_program, self.novelty_llm)

    def _is_novel(self, program_id: int, island_idx: int) -> bool:
        """
        Determine if a program is novel based on diversity to existing programs

        Args:
            program_id: ID of an already-stored program to check
            island_idx: Island index

        Returns:
            True if novel, False otherwise
        """
        program = self.programs[program_id]
        island_index: Optional[_IslandNoveltyIndex] = None
        if self.embedding_client is not None and self.similarity_threshold > 0.0:
            island_index = self._island_novelty_indices.get(island_idx)
            if island_index is None:
                island_index = _IslandNoveltyIndex()
                self._island_novelty_indices[island_idx] = island_index
            island_index.sync(self.islands[island_idx], self.programs)

        is_novel, embd = evaluate_novelty(
            program,
            self.programs,
            self.islands[island_idx],
            self.embedding_client,
            self.similarity_threshold,
            self.novelty_llm,
            island_index=island_index,
        )
        if embd is not None:
            program.embedding = embd
            if is_novel and island_index is not None and program.id in self.islands[island_idx]:
                island_index.upsert(program.id, embd)
        return is_novel

    def _metric_rank_key(self, program: Program, metric: str) -> Any:
        """Apply the usual failure ranking when combined_score is requested explicitly."""
        value = program.metrics[metric]
        if metric != "combined_score":
            return value

        valid, fitness = self._program_rank_key(program)
        # Explicit queries compare integers exactly, even beyond float precision.
        if isinstance(value, Integral) and not isinstance(value, bool):
            return valid, int(value)
        return valid, fitness

    def _program_rank_key(self, program: Program) -> Tuple[int, float]:
        """
        Compute a transitive sort key `(is_valid_finite, fitness)` for ranking programs.

        Valid finite evaluations (`1`) always rank above failed, timed-out, empty, or
        non-finite evaluations (`0`) so a failure returning `{"combined_score": 0.0, "error": ...}`
        cannot outscore or displace a valid negative-score solution (e.g. `loss = -5.0`).
        """
        fitness = get_fitness_score(program.metrics, self.config.feature_dimensions)
        if (
            not program.metrics
            or is_failed_evaluation(program.metrics)
            or not math.isfinite(fitness)
        ):
            return (0, fitness)
        return (1, fitness)

    def _is_better(self, program1: Program, program2: Program) -> bool:
        """
        Determine if program1 has better FITNESS than program2

        Uses fitness calculation that excludes MAP-Elites feature dimensions
        to prevent pollution of fitness comparisons.

        Args:
            program1: First program
            program2: Second program

        Returns:
            True if program1 is better than program2
        """
        # If no metrics, use newest
        if not program1.metrics and not program2.metrics:
            return program1.timestamp > program2.timestamp

        # If only one has metrics, it's better
        if program1.metrics and not program2.metrics:
            return True
        if not program1.metrics and program2.metrics:
            return False

        return self._program_rank_key(program1) > self._program_rank_key(program2)

    def _update_archive(self, program: Program) -> None:
        """
        Update the archive of elite programs

        Args:
            program: Program to consider for archive
        """
        if self.population_strategy and self.population_strategy.archive:
            self.archive.intersection_update(self.programs)
            snapshot = self._population_snapshot()
            candidate = self._program_state(program)
            with _strategy_boundary():
                decision = self.population_strategy.archive(snapshot, candidate)
                if (
                    not isinstance(decision, ArchiveDecision)
                    or type(decision.add) is not bool
                    or (decision.evict_id is not None and not isinstance(decision.evict_id, str))
                ):
                    raise ValueError("population_strategy.archive must return ArchiveDecision")
                if not decision.add and decision.evict_id is not None:
                    raise ValueError("archive decision cannot evict without adding")
                if decision.add and program.id in self.archive and decision.evict_id is not None:
                    raise ValueError(
                        "archive decision cannot evict when candidate is already archived"
                    )
                if decision.add and program.id not in self.archive:
                    if decision.evict_id is not None and decision.evict_id not in self.archive:
                        raise ValueError("archive decision must evict an archived program")
                    if len(self.archive) >= self.config.archive_size and decision.evict_id is None:
                        raise ValueError("archive decision must evict when archive is full")
            if not decision.add or program.id in self.archive:
                return
            if decision.evict_id is not None:
                self.archive.remove(decision.evict_id)
            self.archive.add(program.id)
            return

        # If archive not full, add program
        if len(self.archive) < self.config.archive_size:
            self.archive.add(program.id)
            return

        # Clean up stale references and get valid archive programs
        valid_archive_programs = []
        stale_ids = []

        for pid in self.archive:
            if pid in self.programs:
                valid_archive_programs.append(self.programs[pid])
            else:
                stale_ids.append(pid)

        # Remove stale references from archive
        for stale_id in stale_ids:
            self.archive.discard(stale_id)
            logger.debug(f"Removing stale program {stale_id} from archive")

        # If archive is now not full after cleanup, just add the new program
        if len(self.archive) < self.config.archive_size:
            self.archive.add(program.id)
            return

        # Find worst program among valid programs
        if valid_archive_programs:
            worst_program = min(
                valid_archive_programs,
                key=self._program_rank_key,
            )

            # Replace if new program is better
            if self._is_better(program, worst_program):
                self.archive.remove(worst_program.id)
                self.archive.add(program.id)
        else:
            # No valid programs in archive, just add the new one
            self.archive.add(program.id)

    def _update_best_program(self, program: Program) -> None:
        """
        Update the absolute best program tracking

        Args:
            program: Program to consider as the new best
        """
        # If we don't have a best program yet, this becomes the best
        if self.best_program_id is None:
            self.best_program_id = program.id
            logger.debug(f"Set initial best program to {program.id}")
            return

        # Compare with current best program (if it still exists)
        if self.best_program_id not in self.programs:
            logger.warning(
                f"Best program {self.best_program_id} no longer exists, clearing reference"
            )
            self.best_program_id = program.id
            logger.info(f"Set new best program to {program.id}")
            return

        current_best = self.programs[self.best_program_id]

        # Update if the new program is better
        if self._is_better(program, current_best):
            old_id = self.best_program_id
            self.best_program_id = program.id

            # Log the change
            old_score = current_best.metrics.get("combined_score")
            new_score = program.metrics.get("combined_score")
            if fits_in_float(old_score) and fits_in_float(new_score):
                score_diff = new_score - old_score
                logger.info(
                    f"New best program {program.id} replaces {old_id} (combined_score: {old_score:.4f} → {new_score:.4f}, +{score_diff:.4f})"
                )
            else:
                logger.info(f"New best program {program.id} replaces {old_id}")

    def _update_island_best_program(self, program: Program, island_idx: int) -> None:
        """
        Update the best program tracking for a specific island

        Args:
            program: Program to consider as the new best for the island
            island_idx: Island index
        """
        # Ensure island_idx is valid
        if island_idx >= len(self.island_best_programs):
            logger.warning(f"Invalid island index {island_idx}, skipping island best update")
            return

        # If island doesn't have a best program yet, this becomes the best
        current_island_best_id = self.island_best_programs[island_idx]
        if current_island_best_id is None:
            self.island_best_programs[island_idx] = program.id
            logger.debug(f"Set initial best program for island {island_idx} to {program.id}")
            return

        # An archived or global-best program can still exist after leaving this island.
        if (
            current_island_best_id not in self.islands[island_idx]
            or current_island_best_id not in self.programs
        ):
            self._cleanup_stale_island_bests()
            return

        current_island_best = self.programs[current_island_best_id]

        # Update if the new program is better
        if self._is_better(program, current_island_best):
            old_id = current_island_best_id
            self.island_best_programs[island_idx] = program.id

            # Log the change
            old_score = current_island_best.metrics.get("combined_score")
            new_score = program.metrics.get("combined_score")
            if fits_in_float(old_score) and fits_in_float(new_score):
                score_diff = new_score - old_score
                logger.debug(
                    f"Island {island_idx}: New best program {program.id} replaces {old_id} "
                    f"(combined_score: {old_score:.4f} → {new_score:.4f}, +{score_diff:.4f})"
                )
            else:
                logger.debug(
                    f"Island {island_idx}: New best program {program.id} replaces {old_id}"
                )

    def _opt_in_parent(self, island_id: int) -> Optional[Program]:
        """Custom parent selection for one island; None keeps the default sampler.

        A ``select_parent`` strategy hook takes precedence over the built-in
        epsilon-lexicase selector. The built-in path reads only the configured
        case metrics of island members and never copies the population.
        Islands with no existing programs are skipped entirely (the hook is
        never invoked with an empty candidate set).
        """
        if not any(pid in self.programs for pid in self.islands[island_id]):
            return None

        if self.population_strategy and self.population_strategy.select_parent:
            snapshot = self._population_snapshot()
            with _strategy_boundary():
                chosen = self.population_strategy.select_parent(snapshot, island_id)
                if (
                    not isinstance(chosen, str)
                    or chosen not in self.programs
                    or chosen not in self.islands[island_id]
                ):
                    raise ValueError(
                        "population_strategy.select_parent must return an existing "
                        f"program ID from island {island_id}"
                    )
            return self.programs[chosen]

        if self._lexicase_selector is not None:
            candidates = {
                pid: self.programs[pid].metrics
                for pid in self.islands[island_id]
                if pid in self.programs
            }
            chosen_id = self._lexicase_selector.select(candidates)
            if chosen_id is not None:
                return self.programs[chosen_id]
        return None

    def _sample_parent(self, skip_opt_in: bool = False) -> Program:
        """
        Sample a parent program from the current island for the next evolution step

        Returns:
            Parent program from current island
        """
        chosen = None if skip_opt_in else self._opt_in_parent(self.current_island)
        if chosen is not None:
            return chosen

        # Use exploration_ratio and exploitation_ratio to decide sampling strategy
        rand_val = random.random()

        if rand_val < self.config.exploration_ratio:
            # EXPLORATION: Sample from current island (diverse sampling)
            return self._sample_exploration_parent()
        elif rand_val < self.config.exploration_ratio + self.config.exploitation_ratio:
            # EXPLOITATION: Sample from archive (elite programs)
            return self._sample_exploitation_parent()
        else:
            # RANDOM: Sample from any program (remaining probability)
            return self._sample_random_parent()

    def _sample_exploration_parent(self) -> Program:
        """
        Sample a parent for exploration (from current island)
        """
        current_island_programs = self.islands[self.current_island]

        if not current_island_programs:
            # If current island is empty, initialize with best program or random program
            best_program = self.get_best_program()
            if best_program:
                # Create a copy of best program for the empty island (don't reuse same ID)
                copy_program = Program(
                    id=str(uuid.uuid4()),
                    code=best_program.code,
                    changes_description=best_program.changes_description,
                    language=best_program.language,
                    parent_id=best_program.id,
                    generation=best_program.generation,
                    timestamp=time.time(),
                    iteration_found=self.last_iteration,
                    metrics=best_program.metrics.copy(),
                    complexity=best_program.complexity,
                    diversity=best_program.diversity,
                    metadata={"island": self.current_island},
                    artifacts_json=best_program.artifacts_json,
                    artifact_dir=best_program.artifact_dir,
                )
                self.programs[copy_program.id] = copy_program
                self.islands[self.current_island].add(copy_program.id)
                logger.debug(
                    f"Initialized empty island {self.current_island} with copy of best program"
                )
                return copy_program
            else:
                # Use any available program
                return next(iter(self.programs.values()))

        # Clean up stale references and sample from current island
        valid_programs = [pid for pid in current_island_programs if pid in self.programs]

        # Remove stale program IDs from island
        if len(valid_programs) < len(current_island_programs):
            stale_ids = current_island_programs - set(valid_programs)
            logger.debug(
                f"Removing {len(stale_ids)} stale program IDs from island {self.current_island}"
            )
            for stale_id in stale_ids:
                self.islands[self.current_island].discard(stale_id)

        # If no valid programs after cleanup, reinitialize island
        if not valid_programs:
            logger.warning(
                f"Island {self.current_island} has no valid programs after cleanup, reinitializing"
            )
            best_program = self.get_best_program()
            if best_program:
                # Create a copy of best program for the empty island (don't reuse same ID)
                copy_program = Program(
                    id=str(uuid.uuid4()),
                    code=best_program.code,
                    changes_description=best_program.changes_description,
                    language=best_program.language,
                    parent_id=best_program.id,
                    generation=best_program.generation,
                    timestamp=time.time(),
                    iteration_found=self.last_iteration,
                    metrics=best_program.metrics.copy(),
                    complexity=best_program.complexity,
                    diversity=best_program.diversity,
                    metadata={"island": self.current_island},
                    artifacts_json=best_program.artifacts_json,
                    artifact_dir=best_program.artifact_dir,
                )
                self.programs[copy_program.id] = copy_program
                self.islands[self.current_island].add(copy_program.id)
                logger.debug(
                    f"Reinitialized empty island {self.current_island} with copy of best program"
                )
                return copy_program
            else:
                return next(iter(self.programs.values()))

        # Sample from valid programs
        parent_id = random.choice(valid_programs)
        return self.programs[parent_id]

    def _sample_exploitation_parent(self) -> Program:
        """
        Sample a parent for exploitation (from archive/elite programs)
        """
        if not self.archive:
            # Fallback to exploration if no archive
            return self._sample_exploration_parent()

        # Clean up stale references in archive
        valid_archive = [pid for pid in self.archive if pid in self.programs]

        # Remove stale program IDs from archive
        if len(valid_archive) < len(self.archive):
            stale_ids = self.archive - set(valid_archive)
            logger.debug(f"Removing {len(stale_ids)} stale program IDs from archive")
            for stale_id in stale_ids:
                self.archive.discard(stale_id)

        # If no valid archive programs, fallback to exploration
        if not valid_archive:
            logger.warning(
                "Archive has no valid programs after cleanup, falling back to exploration"
            )
            return self._sample_exploration_parent()

        # Prefer programs from current island in archive
        archive_programs_in_island = [
            pid
            for pid in valid_archive
            if self.programs[pid].metadata.get("island") == self.current_island
        ]

        if archive_programs_in_island:
            parent_id = random.choice(archive_programs_in_island)
            return self.programs[parent_id]
        else:
            # Fall back to any valid archive program if current island has none
            parent_id = random.choice(valid_archive)
            return self.programs[parent_id]

    def _sample_random_parent(self) -> Program:
        """
        Sample a completely random parent from all programs
        """
        if not self.programs:
            raise ValueError("No programs available for sampling")

        # Sample randomly from all programs
        program_id = random.choice(list(self.programs.keys()))
        return self.programs[program_id]

    def _sample_from_island_weighted(self, island_id: int) -> Program:
        """
        Sample a parent from a specific island using fitness-weighted selection

        Args:
            island_id: The island to sample from

        Returns:
            Parent program selected using fitness-weighted sampling
        """
        island_id = island_id % len(self.islands)
        island_programs = list(self.islands[island_id])

        if not island_programs:
            # Island is empty, fall back to any available program
            logger.debug(f"Island {island_id} is empty, sampling from all programs")
            return self._sample_random_parent()

        # Select parent from island programs
        if len(island_programs) == 1:
            parent_id = island_programs[0]
        else:
            # Use weighted sampling based on program scores
            island_program_objects = [
                self.programs[pid] for pid in island_programs if pid in self.programs
            ]

            if not island_program_objects:
                # Fallback if programs not found
                parent_id = random.choice(island_programs)
            else:
                # Calculate weights based on fitness scores
                weights = []
                for prog in island_program_objects:
                    fitness = get_fitness_score(prog.metrics, self.config.feature_dimensions)
                    # An infinite weight would make random.choices raise, so a
                    # non-finite score gets the minimum weight
                    if not math.isfinite(fitness):
                        fitness = 0.0
                    # Add small epsilon to avoid zero weights
                    weights.append(max(fitness, 0.001))

                # Normalize weights
                total_weight = sum(weights)
                if total_weight > 0:
                    weights = [w / total_weight for w in weights]
                else:
                    weights = [1.0 / len(island_program_objects)] * len(island_program_objects)

                # Sample parent based on weights
                parent = random.choices(island_program_objects, weights=weights, k=1)[0]
                parent_id = parent.id

        parent = self.programs.get(parent_id)
        if not parent:
            # Should not happen, but handle gracefully
            logger.error(f"Parent program {parent_id} not found in database")
            return self._sample_random_parent()

        return parent

    def _sample_from_island_random(self, island_id: int) -> Program:
        """
        Sample a completely random parent from a specific island (uniform distribution)

        Args:
            island_id: The island to sample from

        Returns:
            Parent program selected uniformly at random
        """
        island_id = island_id % len(self.islands)
        island_programs = list(self.islands[island_id])

        if not island_programs:
            # Island is empty, fall back to any available program
            logger.debug(f"Island {island_id} is empty, sampling from all programs")
            return self._sample_random_parent()

        # Clean up stale references
        valid_programs = [pid for pid in island_programs if pid in self.programs]

        if not valid_programs:
            logger.warning(
                f"Island {island_id} has no valid programs, falling back to random sampling"
            )
            return self._sample_random_parent()

        # Uniform random selection
        parent_id = random.choice(valid_programs)
        return self.programs[parent_id]

    def _sample_from_archive_for_island(self, island_id: int) -> Program:
        """
        Sample a parent from the archive, preferring programs from the specified island

        Args:
            island_id: The island to prefer programs from

        Returns:
            Parent program from archive (preferably from the specified island)
        """
        if not self.archive:
            # Fallback to weighted sampling from island
            logger.debug(f"Archive is empty, falling back to weighted island sampling")
            return self._sample_from_island_weighted(island_id)

        # Clean up stale references in archive
        valid_archive = [pid for pid in self.archive if pid in self.programs]

        if not valid_archive:
            logger.warning(
                "Archive has no valid programs, falling back to weighted island sampling"
            )
            return self._sample_from_island_weighted(island_id)

        island_id = island_id % len(self.islands)

        # Prefer programs from the specified island in archive
        archive_programs_in_island = [
            pid for pid in valid_archive if self.programs[pid].metadata.get("island") == island_id
        ]

        if archive_programs_in_island:
            parent_id = random.choice(archive_programs_in_island)
            return self.programs[parent_id]
        else:
            # Fall back to any valid archive program if island has none
            parent_id = random.choice(valid_archive)
            return self.programs[parent_id]

    def _sample_inspirations(
        self, parent: Program, n: int = 5, island_id: Optional[int] = None
    ) -> List[Program]:
        """
        Sample inspiration programs for the next evolution step.

        For proper island-based evolution, inspirations are sampled ONLY from the
        current island, maintaining genetic isolation between islands.

        Args:
            parent: Parent program
            n: Number of inspirations to sample
            island_id: Explicit island to sample from. If omitted, use the
                parent program's island metadata.

        Returns:
            List of inspiration programs from the current island
        """
        inspirations = []

        # Prefer an explicitly requested island. This matters for
        # sample_from_island(), where archive fallback may return a parent whose
        # metadata belongs to a different island.
        if island_id is None:
            parent_island = parent.metadata.get("island", self.current_island)
        else:
            parent_island = island_id

        parent_island %= len(self.islands)

        if self.population_strategy and self.population_strategy.select_inspirations:
            if n <= 0:
                return []
            snapshot = self._population_snapshot()
            with _strategy_boundary():
                chosen = self.population_strategy.select_inspirations(
                    snapshot, snapshot.programs[parent.id], parent_island, n
                )
                if not isinstance(chosen, Sequence) or isinstance(chosen, (str, bytes)):
                    raise ValueError(
                        "population_strategy.select_inspirations must return a sequence of IDs"
                    )
                ids = tuple(chosen)
                if (
                    len(ids) > n
                    or not all(isinstance(pid, str) for pid in ids)
                    or len(set(ids)) != len(ids)
                    or parent.id in ids
                    or not set(ids) <= snapshot.islands[parent_island]
                    or not all(pid in self.programs for pid in ids)
                ):
                    raise ValueError(
                        "population_strategy.select_inspirations must return at most "
                        f"{n} distinct non-parent program IDs from island {parent_island}"
                    )
            return [self.programs[pid] for pid in ids]

        # Get all programs from the current island
        island_program_ids = list(self.islands[parent_island])
        island_programs = [self.programs[pid] for pid in island_program_ids if pid in self.programs]

        if not island_programs:
            logger.warning(f"Island {parent_island} has no programs for inspiration sampling")
            return []

        # Include the island's best program if available and different from parent
        island_best_id = self.island_best_programs[parent_island]
        if (
            island_best_id is not None
            and island_best_id != parent.id
            and island_best_id in self.programs
            and island_best_id in self.islands[parent_island]
        ):
            island_best = self.programs[island_best_id]
            inspirations.append(island_best)
            logger.debug(
                f"Including island {parent_island} best program {island_best_id} in inspirations"
            )
        elif island_best_id is not None and (
            island_best_id not in self.programs or island_best_id not in self.islands[parent_island]
        ):
            # Clean up stale island best reference
            logger.warning(
                f"Island {parent_island} best program {island_best_id} is no longer in the island, clearing reference"
            )
            self.island_best_programs[parent_island] = None

        # Add top programs from the island as inspirations
        top_n = max(1, int(n * self.config.elite_selection_ratio))
        top_island_programs = self.get_top_programs(n=top_n, island_idx=parent_island)
        for program in top_island_programs:
            if program.id not in [p.id for p in inspirations] and program.id != parent.id:
                inspirations.append(program)

        # Add diverse programs from within the island
        if len(inspirations) < n:
            remaining_slots = n - len(inspirations)

            # Try to sample from different feature cells within the island
            feature_coords = self._calculate_feature_coords(parent)
            nearby_programs = []

            # Create a mapping of feature cells to island programs for efficient lookup
            island_feature_map = {}
            for prog_id in island_program_ids:
                if prog_id in self.programs:
                    prog = self.programs[prog_id]
                    prog_coords = self._calculate_feature_coords(prog)
                    cell_key = self._feature_coords_to_key(prog_coords)
                    island_feature_map[cell_key] = prog_id

            # Try to find programs from nearby feature cells within the island
            for _ in range(remaining_slots * 3):  # Try more times to find nearby programs
                # Perturb coordinates
                perturbed_coords = [
                    max(
                        0,
                        min(
                            self.feature_bins_per_dim.get(dim, self.feature_bins) - 1,
                            c + random.randint(-2, 2),
                        ),
                    )
                    for dim, c in zip(self.config.feature_dimensions, feature_coords)
                ]

                cell_key = self._feature_coords_to_key(perturbed_coords)
                if cell_key in island_feature_map:
                    program_id = island_feature_map[cell_key]
                    if (
                        program_id != parent.id
                        and program_id not in [p.id for p in inspirations]
                        and program_id not in [p.id for p in nearby_programs]
                        and program_id in self.programs
                    ):
                        nearby_programs.append(self.programs[program_id])
                        if len(nearby_programs) >= remaining_slots:
                            break

            # If we still need more, add random programs from the island
            if len(inspirations) + len(nearby_programs) < n:
                remaining = n - len(inspirations) - len(nearby_programs)

                # Get available programs from the island
                excluded_ids = (
                    {parent.id}
                    .union(p.id for p in inspirations)
                    .union(p.id for p in nearby_programs)
                )
                available_island_ids = [
                    pid
                    for pid in island_program_ids
                    if pid not in excluded_ids and pid in self.programs
                ]

                if available_island_ids:
                    random_ids = random.sample(
                        available_island_ids, min(remaining, len(available_island_ids))
                    )
                    random_programs = [self.programs[pid] for pid in random_ids]
                    nearby_programs.extend(random_programs)

            inspirations.extend(nearby_programs)

        # Log island isolation info
        logger.debug(
            f"Sampled {len(inspirations)} inspirations from island {parent_island} "
            f"(island has {len(island_programs)} programs total)"
        )

        return inspirations[:n]

    def _remove_program_if_orphaned(self, program_id: str) -> None:
        """
        Remove a program from the population if it is orphaned.

        A program is considered orphaned when it no longer owns a MAP-Elites cell
        in any island's feature map and is not a member of any island. Such a
        program (e.g. one displaced when its cell was improved) can never be
        sampled again. The current global best is retained as historical best;
        other orphans are removed from ``self.programs`` and the archive.

        Args:
            program_id: ID of the (possibly) orphaned program to check and remove
        """
        if program_id not in self.programs:
            return

        # Still owns a cell in some island? Then it is not orphaned.
        for island_map in self.island_feature_maps:
            if program_id in island_map.values():
                return

        # Still a member of some island? Then it is not orphaned.
        for island in self.islands:
            if program_id in island:
                return

        # A custom archive policy may deliberately retain a displaced elite.
        if (
            self.population_strategy
            and self.population_strategy.archive
            and program_id in self.archive
        ):
            return

        if program_id == self.best_program_id:
            return

        # Fully orphaned - remove from all remaining structures.
        del self.programs[program_id]
        self.archive.discard(program_id)
        self._cleanup_stale_island_bests()
        logger.debug(f"Removed orphaned program {program_id} displaced from its cell")

    def _enforce_population_limit(self, exclude_program_id: Optional[str] = None) -> None:
        """
        Enforce the population size limit by removing worst programs if needed

        Args:
            exclude_program_id: Program ID to never remove (e.g., newly added program)
        """
        best_id = self.best_program_id
        orphan_best = (
            best_id in self.programs
            and not any(best_id in island for island in self.islands)
            and not any(best_id in grid.values() for grid in self.island_feature_maps)
        )
        population_count = len(self.programs) - int(orphan_best)
        if population_count <= self.config.population_size:
            return

        # Calculate how many programs to remove
        num_to_remove = population_count - self.config.population_size

        logger.info(
            f"Population size ({population_count}) exceeds limit ({self.config.population_size}), removing {num_to_remove} programs"
        )

        protected_ids = {best_id, exclude_program_id} - {None}

        all_programs = list(self.programs.values())

        if self.population_strategy and self.population_strategy.evict:
            eligible_ids = {p.id for p in all_programs} - protected_ids
            required = min(num_to_remove, len(eligible_ids))
            snapshot = self._population_snapshot()
            with _strategy_boundary():
                chosen_ids = tuple(
                    self.population_strategy.evict(snapshot, required, frozenset(protected_ids))
                )
                if (
                    len(chosen_ids) != required
                    or not all(isinstance(pid, str) for pid in chosen_ids)
                    or len(set(chosen_ids)) != required
                    or not set(chosen_ids) <= eligible_ids
                ):
                    raise ValueError(
                        "population_strategy.evict must return distinct eligible program IDs"
                    )
            programs_to_remove = [self.programs[pid] for pid in chosen_ids]
        else:
            # Preserve MAP-Elites cell owners until non-owning programs are exhausted.
            elite_ids = set()
            for island_map in self.island_feature_maps:
                elite_ids.update(island_map.values())
            # Within each tier, failed evaluations go before valid ones whatever their score.
            non_elite_pool = [
                p for p in all_programs if p.id not in elite_ids and p.id not in protected_ids
            ]
            if num_to_remove >= len(non_elite_pool):
                programs_to_remove = sorted(non_elite_pool, key=self._program_rank_key)
            else:
                programs_to_remove = heapq.nsmallest(
                    num_to_remove, non_elite_pool, key=self._program_rank_key
                )
            if len(programs_to_remove) < num_to_remove:
                remaining = num_to_remove - len(programs_to_remove)
                elite_pool = [
                    p for p in all_programs if p.id in elite_ids and p.id not in protected_ids
                ]
                if remaining >= len(elite_pool):
                    programs_to_remove.extend(sorted(elite_pool, key=self._program_rank_key))
                else:
                    programs_to_remove.extend(
                        heapq.nsmallest(remaining, elite_pool, key=self._program_rank_key)
                    )

        # Remove the selected programs
        for program in programs_to_remove:
            program_id = program.id

            # Remove from main programs dict
            if program_id in self.programs:
                del self.programs[program_id]

            # Remove from island feature maps
            for island_idx, island_map in enumerate(self.island_feature_maps):
                keys_to_remove = []
                for key, pid in island_map.items():
                    if pid == program_id:
                        keys_to_remove.append(key)
                for key in keys_to_remove:
                    del island_map[key]

            # Remove from islands
            for island in self.islands:
                island.discard(program_id)

            # Remove from archive
            self.archive.discard(program_id)

            logger.debug(f"Removed program {program_id} due to population limit")

        logger.info(f"Population size after cleanup: {len(self.programs)}")

        # Clean up any stale island best program references after removal
        self._cleanup_stale_island_bests()

    # Island management methods
    def set_current_island(self, island_idx: int) -> None:
        """Set which island is currently being evolved"""
        self.current_island = island_idx % len(self.islands)
        logger.debug(f"Switched to evolving island {self.current_island}")

    def next_island(self) -> int:
        """Move to the next island in round-robin fashion"""
        self.current_island = (self.current_island + 1) % len(self.islands)
        logger.debug(f"Advanced to island {self.current_island}")
        return self.current_island

    def increment_island_generation(self, island_idx: Optional[int] = None) -> None:
        """Increment generation counter for an island"""
        idx = island_idx if island_idx is not None else self.current_island
        self.island_generations[idx] += 1
        logger.debug(f"Island {idx} generation incremented to {self.island_generations[idx]}")

    def should_migrate(self) -> bool:
        """Check if migration should occur based on generation counters"""
        if self.population_strategy and self.population_strategy.migration_due:
            snapshot = self._population_snapshot()
            with _strategy_boundary():
                decision = self.population_strategy.migration_due(snapshot)
                if type(decision) is not bool:
                    raise ValueError("population_strategy.migration_due must return bool")
            return decision
        max_generation = max(self.island_generations)
        return (max_generation - self.last_migration_generation) >= self.migration_interval

    def migrate_programs(self) -> None:
        """
        Perform migration between islands

        This should be called periodically to share good solutions between islands
        """
        if len(self.islands) < 2:
            return

        logger.info("Performing migration between islands")

        # Hold on to each source program because an earlier move can displace
        # it from its cell and remove it from self.programs.
        planned_moves: List[Tuple[Program, int]] = []
        if self.population_strategy and self.population_strategy.migrate:
            snapshot = self._population_snapshot()
            with _strategy_boundary():
                moves = tuple(self.population_strategy.migrate(snapshot))
                for move in moves:
                    if not isinstance(move, MigrationMove):
                        raise ValueError(
                            "population_strategy.migrate must return MigrationMove entries"
                        )
                    if not isinstance(move.program_id, str) or move.program_id not in self.programs:
                        raise ValueError(f"migration program does not exist: {move.program_id}")
                    if (
                        isinstance(move.target_island, bool)
                        or not isinstance(move.target_island, Integral)
                        or not 0 <= move.target_island < len(self.islands)
                    ):
                        raise ValueError(f"invalid migration target island: {move.target_island!r}")
                    if not any(move.program_id in island for island in self.islands):
                        raise ValueError(
                            f"migration program is not in an island: {move.program_id}"
                        )
                    if move.program_id in self.islands[int(move.target_island)]:
                        raise ValueError("migration target must differ from source island")
                    planned_moves.append((self.programs[move.program_id], int(move.target_island)))
            for migrant, target_island in planned_moves:
                self._migrate_one(migrant, target_island)
            self.last_migration_generation = max(self.island_generations)
            self._validate_migration_results()
            return

        # Choose every island's migrants from the population before this round. Choosing them
        # while migrating lets an island's top slots go to copies it has just received (which
        # _migrate_one skips), and lets those copies displace its own programs from their cells
        # before they get the chance to migrate.
        for i, island in enumerate(self.islands):
            # Migrant copies are never migrated again, so they must not take migration slots
            island_programs = [
                self.programs[pid]
                for pid in island
                if pid in self.programs and not self.programs[pid].metadata.get("migrant", False)
            ]
            if not island_programs:
                continue

            # Best first; a failed evaluation never takes a slot ahead of a valid program
            island_programs.sort(key=self._program_rank_key, reverse=True)

            # Select top programs for migration
            num_to_migrate = max(1, int(len(island_programs) * self.migration_rate))
            migrants = island_programs[:num_to_migrate]

            # Migrate to adjacent islands (ring topology)
            target_islands = [(i + 1) % len(self.islands), (i - 1) % len(self.islands)]

            for migrant in migrants:
                for target_island in target_islands:
                    planned_moves.append((migrant, target_island))

        for migrant, target_island in planned_moves:
            self._migrate_one(migrant, target_island)

        # Update last migration generation
        self.last_migration_generation = max(self.island_generations)
        logger.info(f"Migration completed at generation {self.last_migration_generation}")

        # Validate migration results
        self._validate_migration_results()

    def _migrate_one(self, migrant: Program, target_island: int) -> None:
        if migrant.metadata.get("migrant", False):
            return
        program_id = migrant.id
        target_island_programs = [
            self.programs[pid] for pid in self.islands[target_island] if pid in self.programs
        ]
        has_duplicate_code = any(p.code == migrant.code for p in target_island_programs)
        if has_duplicate_code:
            logger.debug(
                f"Skipping migration of program {program_id[:8]} to island {target_island} "
                f"(duplicate code already exists)"
            )
            return

        # Adding the copy can evict the source. Read its feedback before admission,
        # then store it under the new ID so re-evaluation can't overwrite either copy.
        feedback = self.get_artifacts(program_id)
        metadata = {**migrant.metadata, "island": target_island, "migrant": True}
        # A worker's novelty pre-check only compared the program with its own island, so
        # add() still has to check the copy against this one (and store its embedding).
        metadata.pop("_novelty_prechecked", None)
        migrant_copy = Program(
            id=str(uuid.uuid4()),
            code=migrant.code,
            changes_description=migrant.changes_description,
            language=migrant.language,
            parent_id=program_id,
            generation=migrant.generation,
            metrics=migrant.metrics.copy(),
            metadata=metadata,
        )
        if self.add(migrant_copy, target_island=target_island) is not None:
            if feedback:
                self.store_artifacts(migrant_copy.id, feedback)
                if self.config.db_path:
                    self._save_program(migrant_copy)
            logger.info("Program %s migrated to island %d", migrant_copy.id[:8], target_island)

    def _validate_migration_results(self) -> None:
        """
        Validate migration didn't create inconsistencies

        Checks that:
        1. Program island metadata matches actual island assignment
        2. No programs are assigned to multiple islands
        3. All island best programs exist and are in correct islands
        """
        seen_program_ids = set()

        for i, island in enumerate(self.islands):
            for program_id in island:
                # Check for duplicate assignments
                if program_id in seen_program_ids:
                    logger.error(f"Program {program_id} assigned to multiple islands")
                    continue
                seen_program_ids.add(program_id)

                # Check program exists
                if program_id not in self.programs:
                    logger.warning(f"Island {i} contains nonexistent program {program_id}")
                    continue

                # Check metadata consistency
                program = self.programs[program_id]
                stored_island = program.metadata.get("island")
                if stored_island != i:
                    logger.warning(
                        f"Island mismatch for program {program_id}: "
                        f"in island {i} but metadata says {stored_island}"
                    )

        # Validate island best programs
        for i, best_id in enumerate(self.island_best_programs):
            if best_id is not None:
                if best_id not in self.programs:
                    logger.warning(f"Island {i} best program {best_id} does not exist")
                elif best_id not in self.islands[i]:
                    logger.warning(f"Island {i} best program {best_id} not in island")

    def _cleanup_stale_island_bests(self) -> None:
        """
        Remove stale island best program references

        Cleans up references to programs that no longer exist in the database
        or are not actually in their assigned islands.
        """
        cleaned_count = 0

        for i, best_id in enumerate(self.island_best_programs):
            if best_id is not None:
                should_clear = False

                # Check if program still exists
                if best_id not in self.programs:
                    logger.debug(
                        f"Clearing stale island {i} best program {best_id} (program deleted)"
                    )
                    should_clear = True
                # Check if program is still in the island
                elif best_id not in self.islands[i]:
                    logger.debug(
                        f"Clearing stale island {i} best program {best_id} (not in island)"
                    )
                    should_clear = True

                if should_clear:
                    self.island_best_programs[i] = None
                    cleaned_count += 1

        if cleaned_count > 0:
            logger.info(f"Cleaned up {cleaned_count} stale island best program references")

            # Recalculate best programs for islands that were cleared
            for i, best_id in enumerate(self.island_best_programs):
                if best_id is None and len(self.islands[i]) > 0:
                    # Find new best program for this island
                    island_programs = [
                        self.programs[pid] for pid in self.islands[i] if pid in self.programs
                    ]
                    if island_programs:
                        # Sort by fitness and update
                        best_program = max(island_programs, key=self._program_rank_key)
                        self.island_best_programs[i] = best_program.id
                        logger.debug(f"Recalculated island {i} best program: {best_program.id}")

    def get_island_stats(self) -> List[dict]:
        """Get statistics for each island"""
        stats = []

        for i, island in enumerate(self.islands):
            island_programs = [self.programs[pid] for pid in island if pid in self.programs]

            if island_programs:
                scores = [
                    get_fitness_score(p.metrics, self.config.feature_dimensions)
                    for p in island_programs
                ]

                best_score = max(scores) if scores else 0.0
                avg_score = sum(scores) / len(scores) if scores else 0.0
                diversity = self._calculate_island_diversity(island_programs)
            else:
                best_score = avg_score = diversity = 0.0

            stats.append(
                {
                    "island": i,
                    "population_size": len(island_programs),
                    "best_score": best_score,
                    "average_score": avg_score,
                    "diversity": diversity,
                    "generation": self.island_generations[i],
                    "is_current": i == self.current_island,
                }
            )

        return stats

    def _calculate_island_diversity(self, programs: List[Program]) -> float:
        """Calculate diversity within an island (deterministic version)"""
        if len(programs) < 2:
            return 0.0

        total_diversity = 0
        comparisons = 0

        # Use deterministic sampling instead of random.sample() to ensure consistent results
        sample_size = min(5, len(programs))  # Reduced from 10 to 5

        # Sort programs by ID for deterministic ordering
        sorted_programs = sorted(programs, key=lambda p: p.id)

        # Take first N programs instead of random sampling
        sample_programs = sorted_programs[:sample_size]

        # Limit total comparisons for performance
        max_comparisons = 6  # Maximum comparisons to prevent long delays

        for i, prog1 in enumerate(sample_programs):
            for prog2 in sample_programs[i + 1 :]:
                if comparisons >= max_comparisons:
                    break

                # Use fast approximation instead of expensive edit distance
                diversity = self._fast_code_diversity(prog1.code, prog2.code)
                total_diversity += diversity
                comparisons += 1

            if comparisons >= max_comparisons:
                break

        return total_diversity / max(1, comparisons)

    def _code_shape(self, code: str) -> Tuple[int, int, frozenset]:
        """
        Length, newline count and character set of one code string, memoized.

        _get_cached_diversity() compares one program against the whole reference set,
        so the same reference strings are re-scanned once per comparison, and the
        program's own string is re-scanned once per reference entry. Each scan is
        O(len(code)); the derived values only depend on the string itself.
        """
        shape = self._code_shape_cache.get(code)
        if shape is None:
            shape = (len(code), code.count("\n"), frozenset(code))
            if len(self._code_shape_cache) >= self._CODE_SHAPE_CACHE_SIZE:
                # Same insertion-order eviction the diversity cache uses
                del self._code_shape_cache[next(iter(self._code_shape_cache))]
            self._code_shape_cache[code] = shape
        return shape

    def _fast_code_diversity(self, code1: str, code2: str) -> float:
        """
        Fast approximation of code diversity using simple metrics

        Returns diversity score (higher = more diverse)
        """
        if code1 == code2:
            return 0.0

        len1, lines1, chars1 = self._code_shape(code1)
        len2, lines2, chars2 = self._code_shape(code2)

        # Length difference (scaled to reasonable range)
        length_diff = abs(len1 - len2)

        # Line count difference
        line_diff = abs(lines1 - lines2)

        # Simple character set difference
        char_diff = len(chars1.symmetric_difference(chars2))

        # Combine metrics (scaled to match original edit distance range)
        diversity = length_diff * 0.1 + line_diff * 10 + char_diff * 0.5

        return diversity

    def _get_cached_diversity(self, program: Program) -> float:
        """
        Get diversity score for a program using cache and reference set

        Args:
            program: The program to calculate diversity for

        Returns:
            Diversity score (cached or newly computed)
        """
        code_hash = hash(program.code)

        # Check cache first
        if code_hash in self.diversity_cache:
            return self.diversity_cache[code_hash]["value"]

        # Update reference set if needed
        if (
            not self.diversity_reference_set
            or len(self.diversity_reference_set) < self.diversity_reference_size
        ):
            self._update_diversity_reference_set()

        # Compute diversity against reference set
        diversity_scores = []
        for ref_code in self.diversity_reference_set:
            if ref_code != program.code:  # Don't compare with itself
                diversity_scores.append(self._fast_code_diversity(program.code, ref_code))

        diversity = (
            sum(diversity_scores) / max(1, len(diversity_scores)) if diversity_scores else 0.0
        )

        # Cache the result with LRU eviction
        self._cache_diversity_value(code_hash, diversity)

        return diversity

    def _update_diversity_reference_set(self) -> None:
        """Update the reference set for diversity calculation"""
        if len(self.programs) == 0:
            return

        # Select diverse programs for reference set
        all_programs = list(self.programs.values())

        if len(all_programs) <= self.diversity_reference_size:
            self.diversity_reference_set = [p.code for p in all_programs]
        else:
            # Precompute per-program character bitmasks (pure ASCII via int.bit_count,
            # mixed/Unicode via frozenset fallback) and maintain incremental min
            # diversity to the selected set in O(k * N) instead of O(k^2 * N).
            ascii_bits = tuple(1 << i for i in range(128))
            shapes: List[Tuple[str, int, int, Any]] = []
            for prog in all_programs:
                code = prog.code
                code_len = len(code)
                line_cnt = code.count("\n")
                try:
                    mask = 0
                    for b in set(code.encode("ascii")):
                        mask |= ascii_bits[b]
                    shapes.append((code, code_len, line_cnt, mask))
                except UnicodeEncodeError:
                    shapes.append((code, code_len, line_cnt, frozenset(code)))

            def _pair_div(s1: Tuple[str, int, int, Any], s2: Tuple[str, int, int, Any]) -> float:
                if s1[0] == s2[0]:
                    return 0.0
                m1 = s1[3]
                m2 = s2[3]
                if type(m1) is int and type(m2) is int:
                    char_diff = (m1 ^ m2).bit_count()
                elif type(m1) is int:
                    char_diff = len(frozenset(chr(b) for b in range(128) if (m1 >> b) & 1) ^ m2)
                elif type(m2) is int:
                    char_diff = len(m1 ^ frozenset(chr(b) for b in range(128) if (m2 >> b) & 1))
                else:
                    char_diff = len(m1 ^ m2)
                return abs(s1[1] - s2[1]) * 0.1 + abs(s1[2] - s2[2]) * 10 + char_diff * 0.5

            selected_shapes: List[Tuple[str, int, int, Any]] = []
            remaining = list(range(len(all_programs)))

            # Start with a random program
            first_idx = random.randint(0, len(remaining) - 1)
            first_prog_idx = remaining.pop(first_idx)
            first_shape = shapes[first_prog_idx]
            selected_shapes.append(first_shape)

            # Maintain exact minimum diversity from each remaining candidate to selected_shapes
            min_divs = [_pair_div(shapes[idx], first_shape) for idx in remaining]

            # Greedily add programs that maximize minimum diversity to selected set
            while len(selected_shapes) < self.diversity_reference_size and remaining:
                max_diversity = -1.0
                best_idx = -1

                for i, div in enumerate(min_divs):
                    if div > max_diversity:
                        max_diversity = div
                        best_idx = i

                if best_idx >= 0:
                    chosen_idx = remaining.pop(best_idx)
                    del min_divs[best_idx]
                    chosen_shape = shapes[chosen_idx]
                    selected_shapes.append(chosen_shape)
                    if len(selected_shapes) < self.diversity_reference_size and remaining:
                        for i, cand_idx in enumerate(remaining):
                            d = _pair_div(shapes[cand_idx], chosen_shape)
                            if d < min_divs[i]:
                                min_divs[i] = d

            self.diversity_reference_set = [s[0] for s in selected_shapes]

        logger.debug(
            f"Updated diversity reference set with {len(self.diversity_reference_set)} programs"
        )

    def _cache_diversity_value(self, code_hash: int, diversity: float) -> None:
        """Cache a diversity value with LRU eviction"""
        # Check if cache is full
        if len(self.diversity_cache) >= self.diversity_cache_size:
            # Remove oldest entry. Entries are inserted in increasing timestamp order
            # and dicts preserve insertion order, so the first key is the same entry
            # the previous min()-over-timestamps scan selected, without the O(n) scan.
            del self.diversity_cache[next(iter(self.diversity_cache))]

        # Add new entry
        self.diversity_cache[code_hash] = {"value": diversity, "timestamp": time.time()}

    def _invalidate_diversity_cache(self) -> None:
        """Invalidate the diversity cache when programs change significantly"""
        self.diversity_cache.clear()
        self.diversity_reference_set = []
        logger.debug("Diversity cache invalidated")

    @staticmethod
    def _is_finite_feature_value(value: Any) -> bool:
        """True for a finite real number (int, float or numpy scalar), False for bool,
        NaN, +/-inf and non-numbers."""
        if isinstance(value, bool):
            return False
        try:
            return math.isfinite(value)
        except (TypeError, ValueError):
            return False

    def _update_feature_stats(self, feature_name: str, value: float) -> None:
        """
        Update statistics for a feature dimension

        Non-finite values (NaN, +/-inf, e.g. a NaN combined_score mapped to -inf
        by get_fitness_score) are not recorded: one of them in min/max would make
        min-max scaling return NaN for every later value, collapsing them all
        into bin 0 (#673). Such values are still placed at the ends of the
        dimension by _scale_feature_value.

        Args:
            feature_name: Name of the feature dimension
            value: New value to incorporate into stats
        """
        if not self._is_finite_feature_value(value):
            return
        if feature_name not in self.feature_stats:
            self.feature_stats[feature_name] = {
                "min": value,
                "max": value,
                "values": [],  # Keep recent values for percentile calculation if needed
            }

        stats = self.feature_stats[feature_name]
        stats["min"] = min(stats["min"], value)
        stats["max"] = max(stats["max"], value)

        # Keep recent values for more sophisticated scaling methods
        values = stats["values"]
        values.append(value)
        if len(values) > 1000:  # Limit memory usage
            # The list is trimmed one element at a time, so dropping the head in place
            # is the same window the [-1000:] slice produced, without allocating and
            # copying a fresh 1000-element list on every call once the window is full.
            del values[0]

    def _scale_feature_value(self, feature_name: str, value: float) -> float:
        """
        Scale a feature value according to the configured scaling method

        Args:
            feature_name: Name of the feature dimension
            value: Raw feature value

        Returns:
            Scaled value in range [0, 1]
        """
        if not self._is_finite_feature_value(value):
            # +inf sorts to the top of the dimension; -inf, NaN and non-numbers to the bottom
            return 1.0 if value == math.inf else 0.0

        if feature_name not in self.feature_stats:
            # No stats yet, return normalized by a reasonable default
            return min(1.0, max(0.0, value))

        stats = self.feature_stats[feature_name]

        if self.feature_scaling_method == "minmax":
            # Min-max normalization to [0, 1]
            min_val = stats["min"]
            max_val = stats["max"]

            if max_val == min_val:
                return 0.5  # All values are the same

            scaled = (value - min_val) / (max_val - min_val)
            return min(1.0, max(0.0, scaled))  # Ensure in [0, 1]

        elif self.feature_scaling_method == "percentile":
            # Use percentile ranking
            values = stats["values"]
            if not values:
                return 0.5

            # Count how many values are less than or equal to this value
            count = sum(1 for v in values if v <= value)
            percentile = count / len(values)
            return percentile

        else:
            # Default to min-max if unknown method
            return self._scale_feature_value_minmax(feature_name, value)

    def _scale_feature_value_minmax(self, feature_name: str, value: float) -> float:
        """Helper for min-max scaling"""
        if not self._is_finite_feature_value(value):
            return 1.0 if value == math.inf else 0.0
        if feature_name not in self.feature_stats:
            return min(1.0, max(0.0, value))

        stats = self.feature_stats[feature_name]
        min_val = stats["min"]
        max_val = stats["max"]

        if max_val == min_val:
            return 0.5

        scaled = (value - min_val) / (max_val - min_val)
        return min(1.0, max(0.0, scaled))

    def _serialize_feature_stats(self) -> Dict[str, Any]:
        """
        Serialize feature_stats for JSON storage

        Returns:
            Dictionary that can be JSON-serialized
        """
        serialized = {}
        for feature_name, stats in self.feature_stats.items():
            # Convert to JSON-serializable format
            serialized_stats = {}
            for key, value in stats.items():
                if key == "values":
                    # Limit size to prevent excessive memory usage
                    # Keep only the most recent 100 values for percentile calculations
                    recent = value[-100:] if isinstance(value, list) and len(value) > 100 else value
                    # Feature values can be numpy scalars when Programs are built
                    # outside the evaluator; they are not JSON serializable.
                    if isinstance(recent, list):
                        recent = [item.item() if hasattr(item, "item") else item for item in recent]
                    serialized_stats[key] = recent
                else:
                    # Convert numpy types to Python native types
                    if hasattr(value, "item"):  # numpy scalar
                        serialized_stats[key] = value.item()
                    else:
                        serialized_stats[key] = value
            serialized[feature_name] = serialized_stats
        return serialized

    def _deserialize_feature_stats(
        self, stats_dict: Dict[str, Any]
    ) -> Dict[str, Dict[str, Union[float, List[float]]]]:
        """
        Deserialize feature_stats from loaded JSON

        Args:
            stats_dict: Dictionary loaded from JSON

        Returns:
            Properly formatted feature_stats dictionary
        """
        if not stats_dict:
            return {}

        deserialized = {}
        for feature_name, stats in stats_dict.items():
            if isinstance(stats, dict):
                # Ensure proper structure and types. Checkpoints written before #673
                # could hold non-finite min/max/values; drop those so a resumed run
                # does not keep collapsing every program into bin 0.
                values = [
                    v for v in stats.get("values", []) or [] if self._is_finite_feature_value(v)
                ]
                min_val = stats.get("min", 0.0)
                max_val = stats.get("max", 1.0)
                if not self._is_finite_feature_value(min_val):
                    min_val = min(values) if values else None
                if not self._is_finite_feature_value(max_val):
                    max_val = max(values) if values else None
                if min_val is None or max_val is None:
                    logger.warning(
                        f"Dropping feature_stats for '{feature_name}': no finite values to restore"
                    )
                    continue
                deserialized_stats = {
                    "min": float(min_val),
                    "max": float(max_val),
                    "values": values,
                }
                deserialized[feature_name] = deserialized_stats
            else:
                logger.warning(
                    f"Skipping malformed feature_stats entry for '{feature_name}': {stats}"
                )

        return deserialized

    def log_island_status(self) -> None:
        """Log current status of all islands"""
        stats = self.get_island_stats()
        logger.info("Island Status:")
        for stat in stats:
            current_marker = " *" if stat["is_current"] else "  "
            island_idx = stat["island"]
            island_best_id = (
                self.island_best_programs[island_idx]
                if island_idx < len(self.island_best_programs)
                else None
            )
            best_indicator = f" (best: {island_best_id})" if island_best_id else ""
            logger.info(
                f"{current_marker} Island {stat['island']}: {stat['population_size']} programs, "
                f"best={stat['best_score']:.4f}, avg={stat['average_score']:.4f}, "
                f"diversity={stat['diversity']:.2f}, gen={stat['generation']}{best_indicator}"
            )

    # Artifact storage and retrieval methods

    def store_artifacts(self, program_id: str, artifacts: Dict[str, Union[str, bytes]]) -> None:
        """
        Store artifacts for a program

        Args:
            program_id: ID of the program
            artifacts: Dictionary of artifact name to content
        """
        if not artifacts:
            return

        program = self.get(program_id)
        if not program:
            logger.warning(f"Cannot store artifacts: program {program_id} not found")
            return

        # Check if artifacts are enabled
        artifacts_enabled = os.environ.get("ENABLE_ARTIFACTS", "true").lower() == "true"
        if not artifacts_enabled:
            logger.debug("Artifacts disabled, skipping storage")
            return

        # Split artifacts by size
        small_artifacts = {}
        large_artifacts = {}
        size_threshold = getattr(self.config, "artifact_size_threshold", 32 * 1024)  # 32KB default

        for key, value in artifacts.items():
            # Evaluators also return numpy payloads (residuals, per-case scores), which
            # json.dumps() below rejects. Convert them as to_dict() does for metrics.
            value = _copy_field_value(value)
            size = self._get_artifact_size(value)
            if size <= size_threshold:
                small_artifacts[key] = value
            else:
                large_artifacts[key] = value

        # Store small artifacts as JSON
        if small_artifacts:
            program.artifacts_json = json.dumps(small_artifacts, default=self._artifact_serializer)
            logger.debug(f"Stored {len(small_artifacts)} small artifacts for program {program_id}")

        # Store large artifacts to disk
        if large_artifacts:
            artifact_dir = self._create_artifact_dir(program_id)
            program.artifact_dir = artifact_dir
            for key, value in large_artifacts.items():
                self._write_artifact_file(artifact_dir, key, value)
            logger.debug(f"Stored {len(large_artifacts)} large artifacts for program {program_id}")

    def get_artifacts(self, program_id: str) -> Dict[str, Union[str, bytes]]:
        """
        Retrieve all artifacts for a program

        Args:
            program_id: ID of the program

        Returns:
            Dictionary of artifact name to content
        """
        program = self.get(program_id)
        if not program:
            return {}

        artifacts = {}

        # Load small artifacts from JSON
        if program.artifacts_json:
            try:
                small_artifacts = json.loads(
                    program.artifacts_json, object_hook=self._artifact_deserializer
                )
                artifacts.update(small_artifacts)
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to decode artifacts JSON for program {program_id}: {e}")

        # Load large artifacts from disk
        if program.artifact_dir and os.path.exists(program.artifact_dir):
            disk_artifacts = self._load_artifact_dir(program.artifact_dir)
            artifacts.update(disk_artifacts)

        return artifacts

    def _get_artifact_size(self, value: Union[str, bytes]) -> int:
        """Get size of an artifact value in bytes"""
        if isinstance(value, str):
            return len(value.encode("utf-8"))
        elif isinstance(value, bytes):
            return len(value)
        else:
            return len(str(value).encode("utf-8"))

    def _artifact_serializer(self, obj):
        """JSON serializer for artifacts that handles bytes"""
        if isinstance(obj, bytes):
            return {"__bytes__": base64.b64encode(obj).decode("utf-8")}
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    def _artifact_deserializer(self, dct):
        """JSON deserializer for artifacts that handles bytes"""
        if "__bytes__" in dct:
            return base64.b64decode(dct["__bytes__"])
        return dct

    def _create_artifact_dir(self, program_id: str) -> str:
        """Create artifact directory for a program"""
        base_path = getattr(self.config, "artifacts_base_path", None)
        if not base_path:
            base_path = (
                os.path.join(self.config.db_path or ".", "artifacts")
                if self.config.db_path
                else "./artifacts"
            )

        artifact_dir = os.path.join(base_path, program_id)
        os.makedirs(artifact_dir, exist_ok=True)
        return artifact_dir

    def _cleanup_old_artifacts(self, checkpoint_path: str) -> None:
        """
        Remove artifact directories older than the configured retention period.

        Args:
            checkpoint_path: The path of the current checkpoint being saved, which
                             contains the artifacts folder to be cleaned.
        """
        if not self.config.cleanup_old_artifacts:
            return

        artifacts_base_path = os.path.join(checkpoint_path, "artifacts")

        if not os.path.isdir(artifacts_base_path):
            return

        now = time.time()
        retention_seconds = self.config.artifact_retention_days * 24 * 60 * 60
        deleted_count = 0

        logger.debug(f"Starting artifact cleanup in {artifacts_base_path}...")

        for dirname in os.listdir(artifacts_base_path):
            dirpath = os.path.join(artifacts_base_path, dirname)
            if os.path.isdir(dirpath):
                try:
                    dir_mod_time = os.path.getmtime(dirpath)
                    if (now - dir_mod_time) > retention_seconds:
                        shutil.rmtree(dirpath)
                        deleted_count += 1
                        logger.debug(f"Removed old artifact directory: {dirpath}")
                except FileNotFoundError:
                    # Can happen in race conditions; ignore.
                    continue
                except Exception as e:
                    logger.error(f"Error removing artifact directory {dirpath}: {e}")

        if deleted_count > 0:
            logger.info(f"Cleaned up {deleted_count} old artifact directories.")

    def _write_artifact_file(self, artifact_dir: str, key: str, value: Union[str, bytes]) -> None:
        """Write an artifact to a file"""
        # Percent-encode what a filename can't hold; _load_artifact_dir() decodes it
        safe_key = "".join(
            c if c.isalnum() or c in "._-" else quote(c, safe="", errors="replace") for c in key
        )
        # "." and ".." name a directory, and Windows drops dots at the end of any name:
        # encode them (decoded on load)
        stem = safe_key.rstrip(".")
        safe_key = stem + "%2E" * (len(safe_key) - len(stem))
        if len(safe_key.encode("utf-8")) > 255:
            # Too long for a filename once encoded: drop those characters instead
            safe_key = "".join(c for c in key if c.isalnum() or c in "._-").rstrip(".")
        if not safe_key:
            safe_key = "artifact"

        # safe_key is one path component: separators are percent-encoded above
        file_path = os.path.join(artifact_dir, safe_key)

        try:
            if isinstance(value, str):
                with open(file_path, "w", encoding="utf-8") as f:  # frame: ignore[CWE-22]
                    f.write(value)
            elif isinstance(value, bytes):
                with open(file_path, "wb") as f:  # frame: ignore[CWE-22]
                    f.write(value)
            else:
                # Convert to string and write
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(str(value))
        except Exception as e:
            logger.warning(f"Failed to write artifact {key} to {file_path}: {e}")

    def _load_artifact_dir(self, artifact_dir: str) -> Dict[str, Union[str, bytes]]:
        """Load artifacts from a directory"""
        artifacts = {}

        try:
            for filename in os.listdir(artifact_dir):
                key = unquote(filename)
                file_path = os.path.join(artifact_dir, filename)
                if os.path.isfile(file_path):
                    try:
                        # Try to read as text first
                        with open(file_path, "r", encoding="utf-8") as f:
                            content = f.read()
                        artifacts[key] = content
                    except UnicodeDecodeError:
                        # If text fails, read as binary
                        with open(file_path, "rb") as f:
                            content = f.read()
                        artifacts[key] = content
                    except Exception as e:
                        logger.warning(f"Failed to read artifact file {file_path}: {e}")
        except Exception as e:
            logger.warning(f"Failed to list artifact directory {artifact_dir}: {e}")

        return artifacts

    def log_prompt(
        self,
        program_id: str,
        template_key: str,
        prompt: Dict[str, Any],
        responses: Optional[List[Optional[str]]] = None,
        token_usage: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Log a prompt for a program.
        Only logs if self.config.log_prompts is True.

        Args:
        program_id: ID of the program to log the prompt for
        template_key: Key for the prompt template
        prompt: Prompts in the format {template_key: { 'system': str, 'user': str }}.
        responses: Optional list of responses to the prompt, if available.
            A None entry marks a disabled model that was not called.
        token_usage: Optional token usage dictionary for this LLM call.
        """

        if not self.config.log_prompts:
            return

        if responses is None:
            responses = []
        prompt["responses"] = responses
        if token_usage is not None:
            prompt["token_usage"] = token_usage

        if self.prompts_by_program is None:
            self.prompts_by_program = {}

        if program_id not in self.prompts_by_program:
            self.prompts_by_program[program_id] = {}
        self.prompts_by_program[program_id][template_key] = prompt
