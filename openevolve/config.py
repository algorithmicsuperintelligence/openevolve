"""
Configuration handling for OpenEvolve
"""

import logging
import math
import os
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Union

import dacite
import yaml

if TYPE_CHECKING:
    from openevolve.llm.base import LLMInterface

logger = logging.getLogger(__name__)

_ENV_VAR_PATTERN = re.compile(r"^\$\{([^}]+)\}$")  # ${VAR}


def _resolve_env_var(value: Optional[str]) -> Optional[str]:
    """
    Resolve ${VAR} environment variable reference in a string value.
    In current implementation pattern must match the entire string (e.g., "${OPENAI_API_KEY}"),
    not embedded within other text.

    Args:
        value: The string value that may contain ${VAR} syntax

    Returns:
        The resolved value with environment variable expanded, or original value if no match

    Raises:
        ValueError: If the environment variable is referenced but not set
    """
    if value is None:
        return None

    match = _ENV_VAR_PATTERN.match(value)
    if not match:
        return value

    var_name = match.group(1)
    env_value = os.environ.get(var_name)
    if env_value is None:
        raise ValueError(f"Environment variable {var_name} is not set")
    return env_value


@dataclass
class LLMModelConfig:
    """Configuration for a single LLM model"""

    # API configuration
    api_base: str = None
    api_key: Optional[str] = None
    api_type: Optional[str] = None
    name: str = None

    # LLM provider: "openai" (default), "claude_code" (Claude Code CLI)
    # Also supports "copilot_cli" (GitHub Copilot CLI)
    provider: Optional[str] = None

    # Custom LLM client
    init_client: Optional[Callable] = None

    # Weight for model in ensemble
    weight: float = 1.0

    # Generation parameters
    system_message: Optional[str] = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int = None

    # Set when the model's own temperature is null in the config: it is not sent,
    # and the shared temperature does not replace it
    _omit_temperature: Optional[bool] = None

    # Request parameters
    timeout: int = None
    retries: int = None
    retry_delay: int = None

    # Reproducibility
    random_seed: Optional[int] = None

    # Reasoning parameters
    reasoning_effort: Optional[str] = None

    # Claude Code CLI budget per call (USD)
    max_budget_usd: Optional[float] = None

    # GitHub Copilot CLI budget per call (AI credits)
    max_ai_credits: Optional[float] = None

    # GitHub Copilot CLI: run the agent with all tools pre-approved
    allow_all_tools: Optional[bool] = None

    # Manual mode (human-in-the-loop)
    manual_mode: Optional[bool] = None
    _manual_queue_dir: Optional[str] = None

    def __post_init__(self):
        """Post-initialization to resolve ${VAR} env var references in api_key"""
        if self.api_type is not None and self.api_type not in {"chat_completions", "responses"}:
            raise ValueError("llm.api_type must be 'chat_completions' or 'responses'")
        self.api_key = _resolve_env_var(self.api_key)


VALID_ADAPTIVE_ENSEMBLE_STRATEGIES = ("static", "discounted_ucb1", "discounted_thompson")


def _validate_adaptive_float(
    field_name: str,
    value: Any,
    *,
    min_value: Optional[float] = None,
    min_exclusive: bool = False,
    max_value: Optional[float] = None,
) -> float:
    """Validate a finite numeric AdaptiveEnsembleConfig parameter (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"llm.adaptive_ensemble.{field_name} must be a finite number")
    try:
        fval = float(value)
    except OverflowError:
        raise ValueError(
            f"llm.adaptive_ensemble.{field_name} must be a finite number representable as a float"
        ) from None
    if not math.isfinite(fval):
        raise ValueError(f"llm.adaptive_ensemble.{field_name} must be finite, got {value!r}")
    if min_value is not None:
        if (min_exclusive and fval <= min_value) or (not min_exclusive and fval < min_value):
            op = ">" if min_exclusive else ">="
            raise ValueError(
                f"llm.adaptive_ensemble.{field_name} must be {op} {min_value}, got {value!r}"
            )
    if max_value is not None and fval > max_value:
        raise ValueError(
            f"llm.adaptive_ensemble.{field_name} must be <= {max_value}, got {value!r}"
        )
    return fval


@dataclass
class AdaptiveEnsembleConfig:
    """Opt-in adaptive multi-armed bandit scheduler for the evolution LLM ensemble.

    When omitted (null) or ``strategy == "static"``, OpenEvolve keeps the default
    static weighted sampling and its RNG sequence byte-for-byte unchanged.

    Supported adaptive strategies:
      - ``"discounted_ucb1"``: Discounted UCB1 (Garivier & Moulines, 2008) with
        exponentially decayed effective pull counts and reward sums.
      - ``"discounted_thompson"``: Discounted Beta-Bernoulli Thompson Sampling
        (Raj & Kalyani, 2017) with exponentially decayed Beta pseudo-counts.
    """

    strategy: str = "static"
    discount_factor: float = 0.95
    min_weight: float = 0.05
    warmup_pulls_per_model: int = 1
    ucb_c: float = 0.5
    prior_alpha: float = 1.0
    prior_beta: float = 1.0
    valid_reward: float = 0.25
    improvement_weight: float = 0.75
    improvement_scale: float = 0.1
    cost_penalty_weight: float = 0.0
    token_cost_scale: float = 10000.0
    latency_penalty_weight: float = 0.0
    latency_cost_scale: float = 60.0
    seed: Optional[int] = None

    def __post_init__(self):
        if (
            not isinstance(self.strategy, str)
            or self.strategy not in VALID_ADAPTIVE_ENSEMBLE_STRATEGIES
        ):
            raise ValueError(
                "llm.adaptive_ensemble.strategy must be one of "
                f"{VALID_ADAPTIVE_ENSEMBLE_STRATEGIES}, got {self.strategy!r}"
            )
        self.discount_factor = _validate_adaptive_float(
            "discount_factor",
            self.discount_factor,
            min_value=0.0,
            min_exclusive=True,
            max_value=1.0,
        )
        self.min_weight = _validate_adaptive_float(
            "min_weight",
            self.min_weight,
            min_value=0.0,
            max_value=1.0,
        )
        if (
            isinstance(self.warmup_pulls_per_model, bool)
            or not isinstance(self.warmup_pulls_per_model, int)
            or self.warmup_pulls_per_model < 0
        ):
            raise ValueError(
                "llm.adaptive_ensemble.warmup_pulls_per_model must be a non-negative integer, "
                f"got {self.warmup_pulls_per_model!r}"
            )
        self.ucb_c = _validate_adaptive_float("ucb_c", self.ucb_c, min_value=0.0)
        self.prior_alpha = _validate_adaptive_float(
            "prior_alpha", self.prior_alpha, min_value=0.0, min_exclusive=True
        )
        self.prior_beta = _validate_adaptive_float(
            "prior_beta", self.prior_beta, min_value=0.0, min_exclusive=True
        )
        self.valid_reward = _validate_adaptive_float(
            "valid_reward", self.valid_reward, min_value=0.0
        )
        self.improvement_weight = _validate_adaptive_float(
            "improvement_weight", self.improvement_weight, min_value=0.0
        )
        total_reward_weight = self.valid_reward + self.improvement_weight
        if not math.isfinite(total_reward_weight) or total_reward_weight <= 0.0:
            raise ValueError(
                "llm.adaptive_ensemble.valid_reward + improvement_weight must be positive and finite"
            )
        self.improvement_scale = _validate_adaptive_float(
            "improvement_scale", self.improvement_scale, min_value=0.0, min_exclusive=True
        )
        self.cost_penalty_weight = _validate_adaptive_float(
            "cost_penalty_weight", self.cost_penalty_weight, min_value=0.0
        )
        self.token_cost_scale = _validate_adaptive_float(
            "token_cost_scale", self.token_cost_scale, min_value=0.0, min_exclusive=True
        )
        self.latency_penalty_weight = _validate_adaptive_float(
            "latency_penalty_weight", self.latency_penalty_weight, min_value=0.0
        )
        self.latency_cost_scale = _validate_adaptive_float(
            "latency_cost_scale", self.latency_cost_scale, min_value=0.0, min_exclusive=True
        )
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise ValueError("llm.adaptive_ensemble.seed must be an integer or null")

    @property
    def is_enabled(self) -> bool:
        """True when an adaptive bandit strategy is selected."""
        return self.strategy != "static"

    def validate_for_models(self, models: Sequence[LLMModelConfig]) -> None:
        """Validate ``min_weight`` against the number of active (positive-weight) models."""
        if not self.is_enabled or not models:
            return
        active_count = sum(
            1
            for m in models
            if not isinstance(m.weight, bool)
            and isinstance(m.weight, (int, float))
            and math.isfinite(m.weight)
            and m.weight > 0.0
        )
        if active_count > 0 and self.min_weight * active_count > 1.0 + 1e-12:
            raise ValueError(
                f"llm.adaptive_ensemble.min_weight ({self.min_weight}) exceeds "
                f"1 / {active_count} ({1.0 / active_count:.6g}) for {active_count} active model(s)"
            )


@dataclass
class LLMConfig(LLMModelConfig):
    """Configuration for LLM models"""

    # API configuration
    api_base: str = "https://api.openai.com/v1"
    api_type: Optional[str] = "chat_completions"

    # Generation parameters
    system_message: Optional[str] = "system_message"
    temperature: float | None = 0.7
    top_p: float | None = None
    max_tokens: int = 4096

    # Request parameters
    timeout: int = 60
    retries: int = 3
    retry_delay: int = 5

    # n-model configuration for evolution LLM ensemble
    models: List[LLMModelConfig] = field(default_factory=list)

    # n-model configuration for evaluator LLM ensemble
    evaluator_models: List[LLMModelConfig] = field(default_factory=lambda: [])

    # Backwardes compatibility with primary_model(_weight) options
    primary_model: str = None
    primary_model_weight: float = None
    secondary_model: str = None
    secondary_model_weight: float = None

    # Reasoning parameters (inherited from LLMModelConfig but can be overridden)
    reasoning_effort: Optional[str] = None

    # Manual mode switch
    manual_mode: bool = False

    # Opt-in adaptive multi-armed bandit ensemble scheduler; null or strategy="static"
    # keeps default static weighted sampling and its RNG sequence unchanged.
    # Deliberately the LAST field so positional LLMConfig(...) calls keep their meaning.
    adaptive_ensemble: Optional[AdaptiveEnsembleConfig] = None

    def __post_init__(self):
        """Post-initialization to set up model configurations"""
        super().__post_init__()  # Resolve ${VAR} in api_key at LLMConfig level

        # Handle backward compatibility for primary_model(_weight) and secondary_model(_weight).
        if self.primary_model:
            # Create primary model
            primary_model = LLMModelConfig(
                name=self.primary_model,
                weight=(
                    self.primary_model_weight if self.primary_model_weight is not None else 1.0
                ),
            )
            self.models.append(primary_model)

        if self.secondary_model:
            # Create secondary model (only if weight > 0)
            if self.secondary_model_weight is None or self.secondary_model_weight > 0:
                secondary_model = LLMModelConfig(
                    name=self.secondary_model,
                    weight=(
                        self.secondary_model_weight
                        if self.secondary_model_weight is not None
                        else 0.2
                    ),
                )
                self.models.append(secondary_model)

        # Only validate if this looks like a user config (has some model info)
        # Don't validate during internal/default initialization
        if (
            self.primary_model
            or self.secondary_model
            or self.primary_model_weight
            or self.secondary_model_weight
        ) and not self.models:
            raise ValueError(
                "No LLM models configured. Please specify 'models' array or "
                "'primary_model' in your configuration."
            )

        # If no evaluator models are defined, use the same models as for evolution
        if not self.evaluator_models:
            self.evaluator_models = self.models.copy()

        # Update models with shared configuration values
        shared_config = {
            # `provider` must be shared: without it a top-level `llm.provider`
            # (e.g. "claude_code") never reaches the per-model configs, every model
            # keeps provider=None, and LLMEnsemble silently routes them all to the
            # OpenAI backend. Propagation uses overwrite=False, so an explicit
            # per-model provider still wins.
            "provider": self.provider,
            "api_base": self.api_base,
            "api_key": self.api_key,
            "api_type": self.api_type,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "retries": self.retries,
            "retry_delay": self.retry_delay,
            "random_seed": self.random_seed,
            "reasoning_effort": self.reasoning_effort,
            "manual_mode": self.manual_mode,
        }
        self.update_model_params(shared_config)
        if self.adaptive_ensemble is not None:
            self.adaptive_ensemble.validate_for_models(self.models)

    def update_model_params(self, args: Dict[str, Any], overwrite: bool = False) -> None:
        """Update model parameters for all models"""
        for model in self.models + self.evaluator_models:
            for key, value in args.items():
                if key == "temperature" and model._omit_temperature and not overwrite:
                    continue
                if overwrite or getattr(model, key, None) is None:
                    setattr(model, key, value)

    def rebuild_models(self) -> None:
        """Rebuild the models list after primary_model/secondary_model field changes"""
        # Judges set in the config are separate from the models that are replaced here. Without
        # any, the list holds the evolution models themselves and has to follow them.
        self.evaluator_models = [
            judge
            for judge in self.evaluator_models
            if not any(judge is model for model in self.models)
        ]
        self.models = []

        # Re-run model generation logic from __post_init__
        if self.primary_model:
            # Create primary model
            primary_model = LLMModelConfig(
                name=self.primary_model,
                weight=(
                    self.primary_model_weight if self.primary_model_weight is not None else 1.0
                ),
            )
            self.models.append(primary_model)

        if self.secondary_model:
            # Create secondary model (only if weight > 0)
            if self.secondary_model_weight is None or self.secondary_model_weight > 0:
                secondary_model = LLMModelConfig(
                    name=self.secondary_model,
                    weight=(
                        self.secondary_model_weight
                        if self.secondary_model_weight is not None
                        else 0.2
                    ),
                )
                self.models.append(secondary_model)

        # If no evaluator models are defined, use the same models as for evolution
        if not self.evaluator_models:
            self.evaluator_models = self.models.copy()

        # Update models with shared configuration values
        shared_config = {
            # See the note in __post_init__: `provider` has to be propagated here too,
            # or rebuilding the models drops a top-level provider back to None.
            "provider": self.provider,
            "api_base": self.api_base,
            "api_key": self.api_key,
            "api_type": self.api_type,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "retries": self.retries,
            "retry_delay": self.retry_delay,
            "random_seed": self.random_seed,
            "reasoning_effort": self.reasoning_effort,
        }
        self.update_model_params(shared_config)
        if self.adaptive_ensemble is not None:
            self.adaptive_ensemble.validate_for_models(self.models)


@dataclass
class PromptConfig:
    """Configuration for prompt generation"""

    template_dir: Optional[str] = None
    system_message: str = "system_message"
    island_system_messages: List[Optional[str]] = field(default_factory=list)
    evaluator_system_message: str = "evaluator_system_message"

    # Large-codebase mode: represent programs in prompts via compact changes descriptions
    programs_as_changes_description: bool = False
    system_message_changes_description: Optional[str] = None
    initial_changes_description: str = ""

    # Number of examples to include in the prompt
    num_top_programs: int = 3
    num_diverse_programs: int = 2

    # Template stochasticity
    use_template_stochasticity: bool = True
    template_variations: Dict[str, List[str]] = field(default_factory=dict)

    # Meta-prompting
    # Note: meta-prompting features not implemented
    use_meta_prompting: bool = False
    meta_prompt_weight: float = 0.1

    # Artifact rendering
    include_artifacts: bool = True
    max_artifact_bytes: int = 20 * 1024  # 20KB in prompt
    artifact_security_filter: bool = True

    # Feature extraction and program labeling
    suggest_simplification_after_chars: Optional[int] = (
        500  # Suggest simplifying if program exceeds this many characters
    )
    include_changes_under_chars: Optional[int] = (
        100  # Include change descriptions in features if under this length
    )
    concise_implementation_max_lines: Optional[int] = (
        10  # Label as "concise" if program has this many lines or fewer
    )
    comprehensive_implementation_min_lines: Optional[int] = (
        50  # Label as "comprehensive" if program has this many lines or more
    )

    # Diff summary formatting for "Previous Attempts" section
    diff_summary_max_line_len: int = 100  # Truncate lines longer than this
    diff_summary_max_lines: int = 30  # Max lines per SEARCH/REPLACE block

    # Backward compatibility - deprecated
    code_length_threshold: Optional[int] = (
        None  # Deprecated: use suggest_simplification_after_chars
    )

    num_previous_attempts: Optional[int] = None
    num_inspirations: Optional[int] = None

    def __post_init__(self):
        for name in ("num_previous_attempts", "num_inspirations"):
            count = getattr(self, name)
            if count is not None and count < 0:
                raise ValueError(f"prompt.{name} must be non-negative")


@dataclass
class LexicaseCase:
    """One training-case metric considered by epsilon-lexicase parent selection.

    ``direction`` is required: "min" for error-like metrics, "max" for
    reward-like metrics. Only explicitly listed metrics are ever read.
    """

    metric: str
    direction: str

    def __post_init__(self):
        if not isinstance(self.metric, str) or not self.metric.strip():
            raise ValueError(
                "database.lexicase_selection.cases[].metric must be a non-empty, "
                "non-whitespace string"
            )
        if self.direction not in ("min", "max"):
            raise ValueError(
                "database.lexicase_selection.cases[].direction must be 'min' or 'max', "
                f"got {self.direction!r} for metric {self.metric!r}"
            )


@dataclass
class LexicaseSelectionConfig:
    """Opt-in epsilon-lexicase parent selection (arXiv:1905.13266).

    ``epsilon_mode``: "mad" recomputes epsilon per case as the median absolute
    deviation of the surviving candidates' errors (the paper's dynamic
    variant); "fixed" uses ``epsilon`` in raw metric units on every case.
    ``seed`` seeds an isolated RNG; when null it falls back to
    ``database.random_seed``.
    """

    cases: List[LexicaseCase] = field(default_factory=list)
    epsilon_mode: str = "mad"
    epsilon: float = 0.0
    seed: Optional[int] = None

    def __post_init__(self):
        if not self.cases:
            raise ValueError("database.lexicase_selection.cases must list at least one metric")
        seen = set()
        for case in self.cases:
            if not isinstance(case, LexicaseCase):
                raise ValueError("database.lexicase_selection.cases entries must be mappings")
            if case.metric in seen:
                raise ValueError(
                    f"database.lexicase_selection.cases lists metric {case.metric!r} twice"
                )
            seen.add(case.metric)
        if self.epsilon_mode not in ("fixed", "mad"):
            raise ValueError(
                f"database.lexicase_selection.epsilon_mode must be 'fixed' or 'mad', "
                f"got {self.epsilon_mode!r}"
            )
        if isinstance(self.epsilon, bool) or not isinstance(self.epsilon, (int, float)):
            raise ValueError(
                "database.lexicase_selection.epsilon must be a finite non-negative number"
            )
        try:
            epsilon_float = float(self.epsilon)
        except OverflowError:
            raise ValueError(
                "database.lexicase_selection.epsilon must be a finite non-negative number "
                "representable as a float"
            ) from None
        if not math.isfinite(epsilon_float) or epsilon_float < 0:
            raise ValueError(
                "database.lexicase_selection.epsilon must be a finite non-negative number"
            )
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise ValueError("database.lexicase_selection.seed must be an integer or null")


VALID_PARETO_DIRECTIONS = ("min", "max")
VALID_PARETO_SELECTION_MODES = ("nsga2_tournament", "front_weighted", "crowding_proportional")
VALID_PARETO_INSPIRATION_STRATEGIES = ("default", "pareto_diverse")
VALID_PARETO_ARCHIVE_STRATEGIES = ("default", "nsga2_crowding")


def _pareto_float(name: str, value: Any) -> float:
    """Check representability without rounding integer reference coordinates in storage."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(
        f"database.pareto_selection.{name} must be a finite number representable as a float"
    )


@dataclass
class ParetoObjective:
    """An evaluator metric and optional hypervolume reference in its original units."""

    metric: str
    direction: str
    reference: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.metric, str) or not self.metric.strip():
            raise ValueError(
                "database.pareto_selection.objectives[].metric must be a non-empty, non-whitespace string"
            )
        if self.direction not in VALID_PARETO_DIRECTIONS:
            raise ValueError(
                "database.pareto_selection.objectives[].direction must be 'min' or 'max'"
            )
        if self.reference is not None:
            _pareto_float("objectives[].reference", self.reference)


@dataclass
class ParetoSelectionConfig:
    """Opt-in NSGA-II parent selection and independent archive and inspiration policies."""

    objectives: list[ParetoObjective] = field(default_factory=list)
    selection_mode: str = "nsga2_tournament"
    tournament_size: int = 2
    front_decay: float = 0.5
    inspiration_strategy: str = "default"
    archive_strategy: str = "nsga2_crowding"
    seed: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.objectives, list) or not self.objectives:
            raise ValueError("database.pareto_selection.objectives must list at least one metric")
        if not all(isinstance(obj, ParetoObjective) for obj in self.objectives):
            raise ValueError(
                "database.pareto_selection.objectives entries must be ParetoObjective instances"
            )
        seen = set()
        for obj in self.objectives:
            if obj.metric in seen:
                raise ValueError(
                    f"database.pareto_selection.objectives lists metric {obj.metric!r} twice"
                )
            seen.add(obj.metric)
        for name, options in (
            ("selection_mode", VALID_PARETO_SELECTION_MODES),
            ("inspiration_strategy", VALID_PARETO_INSPIRATION_STRATEGIES),
            ("archive_strategy", VALID_PARETO_ARCHIVE_STRATEGIES),
        ):
            if getattr(self, name) not in options:
                raise ValueError(f"database.pareto_selection.{name} must be one of {options}")
        if (
            isinstance(self.tournament_size, bool)
            or not isinstance(self.tournament_size, int)
            or self.tournament_size < 2
        ):
            raise ValueError("database.pareto_selection.tournament_size must be an integer >= 2")
        self.front_decay = _pareto_float("front_decay", self.front_decay)
        if not 0 < self.front_decay <= 1:
            raise ValueError("database.pareto_selection.front_decay must be in (0, 1]")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise ValueError("database.pareto_selection.seed must be an integer or null")


@dataclass
class DatabaseConfig:
    """Configuration for the program database"""

    # General settings
    db_path: Optional[str] = None  # Path to store database on disk
    in_memory: bool = True

    # Prompt and response logging to programs/<id>.json
    log_prompts: bool = True

    # Evolutionary parameters
    population_size: int = 1000
    archive_size: int = 100
    num_islands: int = 5
    # Entry i is the program island i starts from; null or missing keeps the default.
    # Island 0 always starts from the initial program passed on the command line.
    island_initial_programs: List[Optional[str]] = field(default_factory=list)

    # Selection parameters
    elite_selection_ratio: float = 0.1
    exploration_ratio: float = 0.2
    exploitation_ratio: float = 0.7
    # Note: diversity_metric fixed to "edit_distance"
    diversity_metric: str = "edit_distance"  # Options: "edit_distance", "feature_based"

    # Feature map dimensions for MAP-Elites
    # Default to complexity and diversity for better exploration
    # CRITICAL: For custom dimensions, evaluators must return RAW VALUES, not bin indices
    # Built-in: "complexity", "diversity", "score" (always available)
    # Custom: Any metric from your evaluator (must be continuous values)
    feature_dimensions: List[str] = field(
        default_factory=lambda: ["complexity", "diversity"],
        metadata={
            "help": "List of feature dimensions for MAP-Elites grid. "
            "Built-in dimensions: 'complexity', 'diversity', 'score'. "
            "Custom dimensions: Must match metric names from evaluator. "
            "IMPORTANT: Evaluators must return raw continuous values for custom dimensions, "
            "NOT pre-computed bin indices. OpenEvolve handles all scaling and binning internally."
        },
    )
    feature_bins: Union[int, Dict[str, int]] = 10  # Can be int (all dims) or dict (per-dim)
    diversity_reference_size: int = 20  # Size of reference set for diversity calculation

    # Migration parameters for island-based evolution
    migration_interval: int = 50  # Migrate every N generations
    migration_rate: float = 0.1  # Fraction of population to migrate

    # Random seed for reproducible sampling
    random_seed: Optional[int] = 42

    # Artifact storage
    artifacts_base_path: Optional[str] = None  # Defaults to db_path/artifacts
    artifact_size_threshold: int = 32 * 1024  # 32KB threshold
    cleanup_old_artifacts: bool = True
    artifact_retention_days: int = 30
    max_snapshot_artifacts: Optional[int] = (
        100  # Max artifacts in worker snapshots (None=unlimited)
    )

    novelty_llm: Optional["LLMInterface"] = None
    embedding_model: Optional[str] = None
    # OpenAI-compatible base URL for embeddings (e.g. OpenRouter or a local server);
    # falls back to the OPENAI_EMBEDDING_BASE_URL environment variable
    embedding_api_base: Optional[str] = None
    similarity_threshold: float = 0.99

    # Append opt-in selectors to preserve positional DatabaseConfig calls.
    lexicase_selection: Optional[LexicaseSelectionConfig] = None
    pareto_selection: ParetoSelectionConfig | None = None

    def __post_init__(self) -> None:
        self.validate_selection()

    def validate_selection(self) -> None:
        """Also checked at database construction after any programmatic config changes."""
        if self.lexicase_selection is not None and self.pareto_selection is not None:
            raise ValueError(
                "database.lexicase_selection and database.pareto_selection cannot both be set"
            )

    def validate_island_initial_programs(self) -> None:
        """Check island_initial_programs against num_islands and the island 0 rule"""
        if len(self.island_initial_programs) > self.num_islands:
            raise ValueError(
                "database.island_initial_programs has more entries than database.num_islands"
            )

        if self.island_initial_programs and self.island_initial_programs[0] is not None:
            raise ValueError(
                "database.island_initial_programs[0] must be null; island 0 starts from the "
                "initial program passed on the command line"
            )


@dataclass
class EvaluatorConfig:
    """Configuration for program evaluation"""

    # General settings
    timeout: int = 300  # Maximum evaluation time in seconds
    max_retries: int = 3

    # Limit for the memory of one evaluation with all its child processes. Works only with
    # isolation "process"
    memory_limit_mb: Optional[int] = None
    # Note: cpu_limit not implemented
    cpu_limit: Optional[float] = None

    # Evaluation strategies
    cascade_evaluation: bool = True
    cascade_thresholds: List[float] = field(default_factory=lambda: [0.5, 0.75, 0.9])

    # Parallel evaluation
    parallel_evaluations: int = 1
    # Note: distributed evaluation not implemented
    distributed: bool = False

    # LLM-based feedback
    use_llm_feedback: bool = False
    llm_feedback_weight: float = 0.1
    # [low, high]: judge scores outside this range are discarded. None uses [0.0, 1.0]
    # with the built-in evaluation template and no bounds with a custom one.
    llm_score_bounds: Optional[List[float]] = None
    # Remove comments and docstrings from Python candidates before judging them.
    llm_feedback_strip_comments: bool = False

    # Artifact handling
    enable_artifacts: bool = True
    max_artifact_storage: int = 100 * 1024 * 1024  # 100MB per program

    # Extra keyword arguments forwarded to the user's evaluate() function
    # (only applied when its signature accepts them; see openevolve.evaluator).
    # Settable via YAML ('evaluator.evaluator_args') or the --evaluator-args CLI flag.
    evaluator_args: Optional[Dict[str, Any]] = None

    # Optional override for the ProcessParallelController's submission-to-result
    # deadline (seconds, positive and finite). Replaces the derived watchdog
    # estimate entirely, including its queue allowance and buffer (issue #676).
    # Appended last so existing positional EvaluatorConfig(...) calls keep
    # their meaning.
    result_timeout: Optional[float] = None

    # "none": evaluate() runs in a thread of the worker, which cannot be stopped. "process": it
    # runs in a process that a crash, a timeout or too much memory ends without the worker. No
    # sandbox: programs still have your files, network and API keys.
    isolation: str = "none"

    def __post_init__(self):
        if self.isolation not in ("none", "process"):
            raise ValueError(
                f"evaluator.isolation must be 'none' or 'process', got {self.isolation!r}"
            )
        limit = self.memory_limit_mb
        if self.isolation == "process" and limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                raise ValueError(
                    f"evaluator.memory_limit_mb must be a positive integer or null, got {limit!r}"
                )

        if self.result_timeout is not None:
            validate_result_timeout(self.result_timeout)

        bounds = self.llm_score_bounds
        if bounds is not None:
            if (
                not isinstance(bounds, (list, tuple))
                or len(bounds) != 2
                or any(isinstance(b, bool) or not isinstance(b, (int, float)) for b in bounds)
                or any(math.isnan(b) for b in bounds)
                or bounds[0] > bounds[1]
            ):
                raise ValueError(
                    "evaluator.llm_score_bounds must be null or [low, high] with low <= high, "
                    f"got {bounds!r}"
                )
            self.llm_score_bounds = [float(b) for b in bounds]


def validate_result_timeout(value) -> float:
    """Validate an evaluator.result_timeout override (issue #676).

    Rejects booleans, non-numbers, and non-finite or non-positive values.
    Used both at EvaluatorConfig construction and when the controller freezes
    the run budget, since the config is mutable after construction.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("evaluator.result_timeout must be a positive finite number of seconds")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("evaluator.result_timeout must be a positive finite number of seconds")
    return value


@dataclass
class EvolutionTraceConfig:
    """Configuration for evolution trace logging"""

    enabled: bool = False
    format: str = "jsonl"  # Options: "jsonl", "json", "hdf5"
    include_code: bool = False
    include_prompts: bool = True
    # Also record iterations that failed before a child program existed (unparseable
    # response, diff that did not apply, ...) in <output_path stem>_failures.jsonl
    include_failures: bool = False
    output_path: Optional[str] = None
    buffer_size: int = 10
    compress: bool = False


@dataclass
class Config:
    """Master configuration for OpenEvolve"""

    # General settings
    max_iterations: int = 10000
    checkpoint_interval: int = 100
    checkpoint_on_improvement: bool = False
    log_level: str = "INFO"
    log_dir: Optional[str] = None
    # Optional prefix applied to all OpenEvolve logger names (e.g. "run1" logs
    # as "run1.openevolve.*"), useful to tell apart concurrent runs (issue #290)
    logger_prefix: Optional[str] = None
    random_seed: Optional[int] = 42
    language: str = None
    file_suffix: str = ".py"

    # Component configurations
    llm: LLMConfig = field(default_factory=LLMConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    evaluator: EvaluatorConfig = field(default_factory=EvaluatorConfig)
    evolution_trace: EvolutionTraceConfig = field(default_factory=EvolutionTraceConfig)

    # Evolution settings
    diff_based_evolution: bool = True
    # With diff_based_evolution, the chance that an iteration asks for a full rewrite instead
    # of SEARCH/REPLACE diffs (issue #116). 0.0 keeps every iteration diff-based
    full_rewrite_probability: float = 0.0
    max_code_length: int = 10000
    # Revert any LLM edits outside the EVOLVE-BLOCK-START/END regions
    enforce_evolve_blocks: bool = False
    diff_pattern: str = r"<<<<<<< SEARCH\n(.*?)=======\n(.*?)>>>>>>> REPLACE"

    # Early stopping settings
    early_stopping_patience: Optional[int] = None
    convergence_threshold: float = 0.001
    early_stopping_metric: str = "combined_score"

    # Parallel controller settings
    max_tasks_per_child: Optional[int] = None
    max_total_tokens: Optional[int] = None

    def __post_init__(self):
        self.validate_token_budget()

    def validate_token_budget(self) -> None:
        limit = self.max_total_tokens
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("max_total_tokens must be a positive integer or null")

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Config":
        """Load configuration from a YAML file"""
        config_path = Path(path).resolve()
        with open(config_path, "r", encoding="utf-8") as f:
            # A file with no settings (empty, or only comments) loads as None
            config_dict = yaml.safe_load(f) or {}
        config = cls.from_dict(config_dict)

        # Resolve template_dir relative to config file location
        if config.prompt.template_dir:
            template_path = Path(config.prompt.template_dir)
            if not template_path.is_absolute():
                config.prompt.template_dir = str((config_path.parent / template_path).resolve())

        # Resolve island_initial_programs relative to config file location
        config.database.island_initial_programs = [
            (
                str((config_path.parent / seed_path).resolve())
                if seed_path is not None and not Path(seed_path).is_absolute()
                else seed_path
            )
            for seed_path in config.database.island_initial_programs
        ]

        return config

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        if "diff_pattern" in config_dict:
            try:
                re.compile(config_dict["diff_pattern"])
            except re.error as e:
                raise ValueError(f"Invalid regex pattern in diff_pattern: {e}")

        if "llm" in config_dict:
            # 'model' is not a config field (models are 'llm.models' or
            # 'llm.primary_model'), and dacite silently drops unknown keys. Left
            # unchecked, such configs pass validation with an empty model ensemble
            # and every LLM call later fails with "IndexError: list index out of
            # range" (issue #427). Fail here with the correct spelling instead.
            if isinstance(config_dict["llm"], dict) and "model" in config_dict["llm"]:
                raise ValueError(
                    "Invalid config key 'llm.model'. Use 'llm.primary_model' or the "
                    "'llm.models' array instead (see README configuration section)."
                )

            for key in ("models", "evaluator_models"):
                for entry in config_dict["llm"].get(key) or []:
                    if isinstance(entry, dict) and entry.get("temperature", 0) is None:
                        entry["_omit_temperature"] = True

            if isinstance(config_dict["llm"], dict) and "adaptive_ensemble" in config_dict["llm"]:
                adaptive_val = config_dict["llm"]["adaptive_ensemble"]
                if isinstance(adaptive_val, dict):
                    allowed = {f.name for f in fields(AdaptiveEnsembleConfig)}
                    unknown = set(adaptive_val) - allowed
                    if unknown:
                        raise ValueError(
                            "Unknown llm.adaptive_ensemble keys: " + ", ".join(sorted(unknown))
                        )
                elif adaptive_val is not None and not isinstance(
                    adaptive_val, AdaptiveEnsembleConfig
                ):
                    raise ValueError("llm.adaptive_ensemble must be a mapping or null")

        # dacite silently drops unknown keys; a typo inside the lexicase block
        # would otherwise disable the intended behavior without any warning.
        db_dict = config_dict.get("database")
        if isinstance(db_dict, dict) and isinstance(db_dict.get("lexicase_selection"), dict):
            lex_dict = db_dict["lexicase_selection"]
            allowed = {f.name for f in fields(LexicaseSelectionConfig)}
            unknown = set(lex_dict) - allowed
            if unknown:
                raise ValueError(
                    "Unknown database.lexicase_selection keys: " + ", ".join(sorted(unknown))
                )
            case_allowed = {f.name for f in fields(LexicaseCase)}
            cases = lex_dict.get("cases")
            if isinstance(cases, list):
                for entry in cases:
                    if isinstance(entry, dict):
                        unknown = set(entry) - case_allowed
                        if unknown:
                            raise ValueError(
                                "Unknown database.lexicase_selection.cases keys: "
                                + ", ".join(sorted(unknown))
                            )

        if isinstance(db_dict, dict):
            pareto = db_dict.get("pareto_selection")
            if isinstance(pareto, dict):
                unknown = set(pareto) - {f.name for f in fields(ParetoSelectionConfig)}
                if unknown:
                    raise ValueError(
                        "Unknown database.pareto_selection keys: "
                        + ", ".join(sorted(map(str, unknown)))
                    )
                objectives = pareto.get("objectives", [])
                if not isinstance(objectives, list) or not objectives:
                    raise ValueError(
                        "database.pareto_selection.objectives must be a list with at least one metric"
                    )
                allowed = {f.name for f in fields(ParetoObjective)}
                for entry in objectives:
                    if isinstance(entry, dict):
                        unknown = set(entry) - allowed
                        if unknown:
                            raise ValueError(
                                "Unknown database.pareto_selection.objectives keys: "
                                + ", ".join(sorted(map(str, unknown)))
                            )
            elif pareto is not None and not isinstance(pareto, ParetoSelectionConfig):
                raise ValueError("database.pareto_selection must be a mapping or null")

        config: Config = dacite.from_dict(
            data_class=cls,
            data=config_dict,
            config=dacite.Config(
                cast=[List, Union],
                forward_references={"LLMInterface": Any},
            ),
        )

        if config.database.random_seed is None and config.random_seed is not None:
            config.database.random_seed = config.random_seed

        if len(config.prompt.island_system_messages) > config.database.num_islands:
            raise ValueError(
                "prompt.island_system_messages has more entries than database.num_islands"
            )

        config.database.validate_island_initial_programs()

        config.validate_evolution_mode()

        config.resolve_system_message()

        return config

    def resolve_system_message(self) -> None:
        """Make a system message set under llm reach the prompt.

        The prompt sampler only reads prompt.system_message, so a message set as
        llm.system_message used to be replaced by the default template without a warning.
        Afterwards both fields hold the message in use, so a second call does nothing.
        """
        llm_message = self.llm.system_message
        if llm_message is None or llm_message == LLMConfig.system_message:
            return
        if self.prompt.system_message == PromptConfig.system_message:
            logger.warning(
                "llm.system_message is not read by the prompt sampler; using it as "
                "prompt.system_message. Set prompt.system_message instead."
            )
            self.prompt.system_message = llm_message
        elif self.prompt.system_message != llm_message:
            logger.warning(
                "Both llm.system_message and prompt.system_message are set; ignoring llm.system_message."
            )
            self.llm.system_message = self.prompt.system_message

    def validate_evolution_mode(self) -> None:
        """Check that diff_based_evolution, full_rewrite_probability and
        prompt.programs_as_changes_description agree"""
        p = self.full_rewrite_probability
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 <= p <= 1.0:
            raise ValueError(f"full_rewrite_probability must be between 0 and 1, got {p!r}")
        if p > 0 and not self.diff_based_evolution:
            raise ValueError(
                "full_rewrite_probability only applies when diff_based_evolution=true "
                "(diff_based_evolution=false already makes every iteration a full rewrite)"
            )
        if self.prompt.programs_as_changes_description and (not self.diff_based_evolution or p > 0):
            raise ValueError(
                "prompt.programs_as_changes_description=true requires diff_based_evolution=true "
                "and full_rewrite_probability=0 (full rewrites cannot reliably update code and "
                "changes_description together)"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: Union[str, Path]) -> None:
        """Save configuration to a YAML file"""
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)


def load_config(config_path: Optional[Union[str, Path]] = None) -> Config:
    """Load configuration from a YAML file or use defaults

    Raises:
        FileNotFoundError: If config_path is given but does not exist
    """
    if config_path:
        # A mistyped path must not silently run with the default configuration
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file '{config_path}' not found")
        config = Config.from_yaml(config_path)
    else:
        config = Config()

        # Use environment variables if available
        api_key = os.environ.get("OPENAI_API_KEY")
        api_base = os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1")

        config.llm.update_model_params({"api_key": api_key, "api_base": api_base})

    # Make the system message available to the individual models, in case it is not provided from the prompt sampler
    config.llm.update_model_params({"system_message": config.prompt.system_message})

    return config
