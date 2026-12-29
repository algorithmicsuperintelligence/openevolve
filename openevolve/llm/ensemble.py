"""
Model ensemble for LLMs
"""

import asyncio
import hashlib
import logging
import math
import random
from typing import Any, Dict, List, Optional, Tuple

from openevolve.config import AdaptiveEnsembleConfig, LLMModelConfig
from openevolve.llm.bandit import BanditEnsembleScheduler
from openevolve.llm.base import LLMInterface
from openevolve.llm.openai import OpenAILLM

logger = logging.getLogger(__name__)

_USAGE_COUNTS = ("prompt_tokens", "completion_tokens", "total_tokens")


def add_usage(usage: Optional[Dict[str, Any]], extra: Any) -> Optional[Dict[str, Any]]:
    """`usage` with the token counts and the number of calls in `extra` added.

    `usage` counts as one call unless it has a `calls` count. An `extra` that is not a usage
    dict from at least one call leaves `usage` unchanged.
    """
    if not isinstance(extra, dict) or not extra.get("calls"):
        return usage
    merged = dict(usage or {})
    for key in _USAGE_COUNTS:
        merged[key] = (merged.get(key) or 0) + (extra.get(key) or 0)
    merged["calls"] = (merged.get("calls", 1) if usage else 0) + extra["calls"]
    return merged


def take_usage(llm: Any) -> Optional[Dict[str, Any]]:
    """`llm.take_usage()`, or None for an LLM that does not sum its usage"""
    take = getattr(llm, "take_usage", None)
    usage = take() if callable(take) else None
    return usage if isinstance(usage, dict) else None


_PROVIDER_REGISTRY = {
    "openai": lambda cfg: OpenAILLM(cfg),
}

try:
    from openevolve.llm.claude_code import ClaudeCodeLLM

    _PROVIDER_REGISTRY["claude_code"] = lambda cfg: ClaudeCodeLLM(cfg)
except ImportError:
    pass

try:
    from openevolve.llm.copilot_cli import CopilotCLILLM

    _PROVIDER_REGISTRY["copilot_cli"] = lambda cfg: CopilotCLILLM(cfg)
except ImportError:
    pass

try:
    from openevolve.llm.codex_app_server import CodexAppServerLLM

    _PROVIDER_REGISTRY["codex_app_server"] = lambda cfg: CodexAppServerLLM(cfg)
except ImportError:
    pass


def _create_model(model_cfg: LLMModelConfig) -> LLMInterface:
    if model_cfg.init_client:
        return model_cfg.init_client(model_cfg)
    provider = getattr(model_cfg, "provider", None)
    if provider and provider in _PROVIDER_REGISTRY:
        return _PROVIDER_REGISTRY[provider](model_cfg)
    return OpenAILLM(model_cfg)


class LLMEnsemble:
    """Ensemble of LLMs"""

    def __init__(
        self,
        models_cfg: List[LLMModelConfig],
        adaptive_config: Optional[AdaptiveEnsembleConfig] = None,
    ):
        self.models_cfg = models_cfg

        # Validate weights before initializing clients, which may have side effects.
        self.weights = [model.weight for model in models_cfg]
        if any(not math.isfinite(weight) or weight < 0 for weight in self.weights):
            raise ValueError("LLM ensemble weights must be finite and non-negative")
        total = sum(self.weights)
        if self.weights and total <= 0:
            raise ValueError("LLM ensemble must contain at least one model with a positive weight")
        if not math.isfinite(total):
            # Finite weights can still overflow when added. Rescale only this
            # case so ordinary normalization and seeded sampling stay unchanged.
            scale = max(self.weights)
            self.weights = [weight / scale for weight in self.weights]
            total = sum(self.weights)
        self.weights = [weight / total for weight in self.weights]

        # Validate adaptive scheduler configuration before initializing clients.
        self.adaptive_config = adaptive_config
        self.bandit_scheduler: Optional[BanditEnsembleScheduler] = None
        if adaptive_config is not None and adaptive_config.is_enabled and models_cfg:
            fallback_seed = (
                models_cfg[0].random_seed
                if hasattr(models_cfg[0], "random_seed") and models_cfg[0].random_seed is not None
                else None
            )
            self.bandit_scheduler = BanditEnsembleScheduler(
                models_cfg,
                adaptive_config,
                fallback_seed=fallback_seed,
            )

        self.models = [_create_model(model_cfg) for model_cfg in models_cfg]

        # Set up random state for deterministic model selection
        self.random_state = random.Random()
        # Initialize with seed from first model's config if available
        if (
            models_cfg
            and hasattr(models_cfg[0], "random_seed")
            and models_cfg[0].random_seed is not None
        ):
            self.random_state.seed(models_cfg[0].random_seed)
            logger.debug(
                f"LLMEnsemble: Set random seed to {models_cfg[0].random_seed} for deterministic model selection"
            )

        # Only log if we have multiple models or this is the first ensemble
        if len(models_cfg) > 1 or not hasattr(logger, "_ensemble_logged"):
            logger.info(
                f"Initialized LLM ensemble with models: "
                + ", ".join(
                    f"{model.name} (weight: {weight:.2f})"
                    for model, weight in zip(models_cfg, self.weights)
                )
            )
            logger._ensemble_logged = True

        self.last_usage: Optional[Dict[str, Any]] = None
        # Usage summed over every call since the last take_usage()
        self._usage: Optional[Dict[str, Any]] = None
        # Configured name and index of the model sampled for the latest request
        self.last_model: Optional[str] = None
        self.last_model_index: Optional[int] = None
        # Set by reseed(); gives each iteration's requests their own seed
        self._iteration: Optional[int] = None

    def _resolve_model_index(self, model_index: Optional[int]) -> int:
        """Validate an explicit model index or sample one from the ensemble."""
        if model_index is None:
            return self._sample_index()
        if isinstance(model_index, bool) or not isinstance(model_index, int):
            raise ValueError(f"model_index must be an integer, got {model_index!r}")
        if not 0 <= model_index < len(self.models):
            raise IndexError(
                f"model_index {model_index} out of range for ensemble of size {len(self.models)}"
            )
        self.last_model = self.models_cfg[model_index].name
        self.last_model_index = model_index
        logger.info(f"Sampled model: {self.last_model}")
        return model_index

    async def generate(self, prompt: str, *, model_index: Optional[int] = None, **kwargs) -> str:
        """Generate text using a selected or randomly sampled model"""
        index = self._resolve_model_index(model_index)
        model = self.models[index]
        res = await model.generate(prompt, **self._request_kwargs(index, kwargs))
        self._record_usage(model)
        return res

    async def generate_with_context(
        self,
        system_message: str,
        messages: List[Dict[str, str]],
        *,
        model_index: Optional[int] = None,
        **kwargs,
    ) -> str:
        """Generate text using a system message and conversational context"""
        index = self._resolve_model_index(model_index)
        model = self.models[index]
        res = await model.generate_with_context(
            system_message, messages, **self._request_kwargs(index, kwargs)
        )
        self._record_usage(model)
        return res

    def _record_usage(self, model: LLMInterface) -> None:
        """Keep the usage `model` reported for the call it just answered"""
        self.last_usage = getattr(model, "last_usage", None)
        if isinstance(self.last_usage, dict):
            self._usage = add_usage(self._usage, dict(self.last_usage, calls=1))

    def take_usage(self) -> Optional[Dict[str, Any]]:
        """Token counts and number of calls summed since the last take, or None; restarts the sum"""
        usage, self._usage = self._usage, None
        return usage

    def reseed(self, iteration: int) -> None:
        """Seed model sampling from the configured seed and `iteration`, so the pick depends
        on the iteration rather than on how many picks this worker process has already made"""
        seed = getattr(self.models_cfg[0], "random_seed", None) if self.models_cfg else None
        if seed is not None:
            self.random_state.seed(f"{seed}:{iteration}")
        self._iteration = iteration

    def _request_kwargs(self, index: int, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """After reseed(iteration), send a seed derived from the model's seed and the
        iteration. A fixed seed would make every identical prompt (common early on, when
        iterations share a parent) return the identical response on providers that honour it"""
        if self._iteration is None or "seed" in kwargs:
            return kwargs
        seed = getattr(self.models_cfg[index], "random_seed", None)
        if seed is None:
            return kwargs
        digest = hashlib.sha256(f"{seed}:{self._iteration}:request".encode()).digest()
        return {**kwargs, "seed": int.from_bytes(digest[:4], "big") & 0x7FFFFFFF}

    def _sample_index(self) -> int:
        """Index of a model sampled from the ensemble (bandit if enabled, else static weights)"""
        if self.bandit_scheduler is not None:
            index = self.bandit_scheduler.select_arm()
        else:
            index = self.random_state.choices(range(len(self.models)), weights=self.weights, k=1)[0]
        self.last_model = self.models_cfg[index].name
        self.last_model_index = index
        logger.info(f"Sampled model: {self.last_model}")
        return index

    def record_outcome(self, model_index: int, reward: float) -> Optional[float]:
        """Record a reward outcome for ``model_index`` when adaptive scheduling is enabled."""
        if self.bandit_scheduler is None:
            return None
        return self.bandit_scheduler.update(model_index, reward)

    def get_bandit_stats(self) -> Optional[Dict[str, Any]]:
        """Return current adaptive bandit statistics, or None when using static weights."""
        if self.bandit_scheduler is None:
            return None
        return self.bandit_scheduler.get_summary()

    def get_bandit_state(self) -> Optional[Dict[str, Any]]:
        """Return serializable adaptive bandit state, or None when using static weights."""
        if self.bandit_scheduler is None:
            return None
        return self.bandit_scheduler.get_state()

    def set_bandit_state(self, state: Dict[str, Any]) -> None:
        """Restore checkpointed adaptive bandit state when adaptive scheduling is enabled."""
        if self.bandit_scheduler is None:
            raise ValueError("Cannot restore bandit state on a static LLMEnsemble")
        self.bandit_scheduler.set_state(state)

    def _sample_model(self) -> LLMInterface:
        """Sample a model from the ensemble based on weights"""
        return self.models[self._sample_index()]

    async def generate_multiple(self, prompt: str, n: int, **kwargs) -> List[str]:
        """Generate multiple texts in parallel"""
        tasks = [self.generate(prompt, **kwargs) for _ in range(n)]
        return await asyncio.gather(*tasks)

    async def parallel_generate(self, prompts: List[str], **kwargs) -> List[str]:
        """Generate responses for multiple prompts in parallel"""
        tasks = [self.generate(prompt, **kwargs) for prompt in prompts]
        return await asyncio.gather(*tasks)

    async def generate_all_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> List[Optional[str]]:
        """Request feedback from positive-weight models.

        Keep a None slot for each disabled model so response indices still match
        the ensemble weights when the evaluator aggregates and logs feedback.
        """
        responses: List[Optional[str]] = []
        for model, weight in zip(self.models, self.weights):
            if weight <= 0:
                responses.append(None)
                continue
            responses.append(await model.generate_with_context(system_message, messages, **kwargs))
            self._record_usage(model)
        return responses
