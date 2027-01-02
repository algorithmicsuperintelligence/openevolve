"""Adaptive multi-armed bandit scheduler for the evolution LLM ensemble.

Supports non-stationary model allocation across long evolutionary runs via:

- ``discounted_ucb1``: Discounted UCB1 (Garivier & Moulines, 2008) with
  exponentially decayed effective pull counts and reward sums.
- ``discounted_thompson``: Discounted Beta-Bernoulli Thompson Sampling
  (Raj & Kalyani, 2017) with exponentially decayed Beta evidence.

Both strategies enforce an optional per-model exploration floor
(``min_weight``) and round-robin initial warm-up so no active model can starve
permanently, use an isolated RNG so global/static random streams are untouched,
and serialize/validate their full state for checkpoint resume.
"""

import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from openevolve.config import AdaptiveEnsembleConfig, LLMModelConfig

_STATE_VERSION = 1
_THOMPSON_PROB_SAMPLES = 512
_MAX_FLOAT = sys.float_info.max


def _safe_positive_ratio(first: float, second: float) -> float:
    """Return ``first / (first + second)`` for positive finite values without overflow."""
    total = first + second
    if math.isfinite(total):
        return first / total
    scale = max(first, second)
    scaled_first = first / scale
    scaled_second = second / scale
    return scaled_first / (scaled_first + scaled_second)


def _finite_float_or_none(value: Any) -> Optional[float]:
    """Convert numeric non-boolean ``value`` to a finite float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None


def _validate_rng_state(state: Any) -> Tuple[int, Tuple[int, ...], Optional[float]]:
    """Validate a checkpointed MT19937 RNG state tuple/list; raise ValueError if corrupt."""
    try:
        version, internal, gauss_next = state
    except (TypeError, ValueError):
        raise ValueError("bandit RNG state must be (version, internal, gauss_next)") from None
    if isinstance(version, bool) or version != 3:
        raise ValueError(f"bandit RNG state version must be 3, got {version!r}")
    if not isinstance(internal, (list, tuple)) or len(internal) != 625:
        raise ValueError("bandit RNG state vector must have 625 entries")
    for word in internal:
        if isinstance(word, bool) or not isinstance(word, int) or not 0 <= word < 2**32:
            raise ValueError("bandit RNG state words must be integers in [0, 2**32)")
    if not any(internal[:624]):
        raise ValueError("bandit RNG state vector must not be all zeros")
    if not 0 <= internal[624] <= 624:
        raise ValueError("bandit RNG state cursor must be in [0, 624]")
    if gauss_next is not None and (
        isinstance(gauss_next, bool)
        or not isinstance(gauss_next, float)
        or not math.isfinite(gauss_next)
    ):
        raise ValueError("bandit RNG gauss_next must be a finite float or null")
    return (3, tuple(internal), gauss_next)


def compute_bandit_reward(
    *,
    valid: bool,
    parent_score: Optional[float],
    child_score: Optional[float],
    config: AdaptiveEnsembleConfig,
    total_tokens: Optional[int] = None,
    latency_seconds: Optional[float] = None,
) -> float:
    """Compute a bounded ``[0.0, 1.0]`` reward for one evolution iteration.

    Reward design:
      - Invalid iterations (LLM error, diff failure, syntax/eval error, timeout,
        non-finite fitness, or rejection) receive ``0.0``.
      - Valid evaluated candidates receive a base validity term plus a smoothly
        saturated positive improvement term:
        ``tanh(max(0, child_score - parent_score) / (max(1, |parent_score|) * improvement_scale))``.
      - Optional token-cost and latency penalties subtract bounded ``tanh``
        terms, and the final value is clipped to ``[0.0, 1.0]``.
      - Completely immune to ``NaN``, ``±inf``, booleans, and overflowing ints.
    """
    if not valid:
        return 0.0

    child_f = _finite_float_or_none(child_score)
    if child_f is None:
        return 0.0

    parent_f = _finite_float_or_none(parent_score)
    if parent_f is None or child_f <= parent_f:
        imp_score = 0.0
    else:
        delta = child_f - parent_f
        if not math.isfinite(delta):
            imp_score = 1.0
        else:
            denom = max(1.0, abs(parent_f))
            scaled = (delta / denom) / config.improvement_scale
            imp_score = 1.0 if not math.isfinite(scaled) else math.tanh(scaled)

    denom_w = config.valid_reward + config.improvement_weight
    if math.isfinite(denom_w):
        base_reward = (config.valid_reward + config.improvement_weight * imp_score) / denom_w
    else:
        scale_w = max(config.valid_reward, config.improvement_weight)
        vr = config.valid_reward / scale_w
        iw = config.improvement_weight / scale_w
        base_reward = (vr + iw * imp_score) / (vr + iw)

    tok_penalty = 0.0
    if config.cost_penalty_weight > 0.0:
        tokens_f = _finite_float_or_none(total_tokens)
        if tokens_f is not None and tokens_f > 0.0:
            scaled_tok = tokens_f / config.token_cost_scale
            tok_penalty = config.cost_penalty_weight * (
                1.0 if not math.isfinite(scaled_tok) else math.tanh(scaled_tok)
            )

    lat_penalty = 0.0
    if config.latency_penalty_weight > 0.0:
        lat_f = _finite_float_or_none(latency_seconds)
        if lat_f is not None and lat_f > 0.0:
            scaled_lat = lat_f / config.latency_cost_scale
            lat_penalty = config.latency_penalty_weight * (
                1.0 if not math.isfinite(scaled_lat) else math.tanh(scaled_lat)
            )

    reward = base_reward - tok_penalty - lat_penalty
    if not math.isfinite(reward):
        return 0.0
    return min(1.0, max(0.0, reward))


class BanditEnsembleScheduler:
    """Non-stationary multi-armed bandit scheduler over an LLM ensemble.

    Arms correspond 1-to-1 with indices into ``models_cfg`` (so duplicate model
    names with distinct hyperparameters are tracked independently). Models with
    ``weight == 0`` are disabled and never selected.
    """

    def __init__(
        self,
        models_cfg: Sequence[LLMModelConfig],
        config: AdaptiveEnsembleConfig,
        fallback_seed: Optional[int] = None,
    ):
        if not isinstance(config, AdaptiveEnsembleConfig):
            raise ValueError("config must be an AdaptiveEnsembleConfig")
        if not config.is_enabled:
            raise ValueError(
                "BanditEnsembleScheduler requires an adaptive strategy "
                "('discounted_ucb1' or 'discounted_thompson'), got 'static'"
            )
        if not models_cfg:
            raise ValueError("BanditEnsembleScheduler requires at least one configured model")

        raw_weights: List[float] = []
        for model in models_cfg:
            w = _finite_float_or_none(model.weight)
            if w is None or w < 0.0:
                raise ValueError("LLM ensemble weights must be finite and non-negative")
            raw_weights.append(w)

        active_indices = tuple(i for i, w in enumerate(raw_weights) if w > 0.0)
        if not active_indices:
            raise ValueError("LLM ensemble must contain at least one model with a positive weight")

        config.validate_for_models(models_cfg)

        total_w = sum(raw_weights)
        if not math.isfinite(total_w):
            scale = max(raw_weights)
            raw_weights = [w / scale for w in raw_weights]
            total_w = sum(raw_weights)
        normalized_weights = tuple(w / total_w for w in raw_weights)

        self.config = config
        self.model_names: Tuple[str, ...] = tuple(str(m.name) for m in models_cfg)
        self.static_weights: Tuple[float, ...] = normalized_weights
        self.active_indices: Tuple[int, ...] = active_indices
        self._active_set = frozenset(active_indices)

        seed = config.seed if config.seed is not None else fallback_seed
        self._rng = random.Random(seed)

        n = len(models_cfg)
        self.selected_counts: List[int] = [0] * n
        self.raw_pulls: List[int] = [0] * n
        self.raw_reward_sums: List[float] = [0.0] * n
        self.last_rewards: List[Optional[float]] = [None] * n
        self.discounted_counts: List[float] = [0.0] * n
        self.discounted_reward_sums: List[float] = [0.0] * n
        self.alphas: List[float] = [
            config.prior_alpha if i in self._active_set else 0.0 for i in range(n)
        ]
        self.betas: List[float] = [
            config.prior_beta if i in self._active_set else 0.0 for i in range(n)
        ]
        self.total_selections: int = 0
        self.total_updates: int = 0

    def _ucb_scores(self) -> Dict[int, float]:
        """Compute current Discounted UCB1 upper confidence bounds for active arms."""
        total_n = sum(self.discounted_counts[i] for i in self.active_indices)
        log_total = math.log(max(total_n, 1.0))
        scores: Dict[int, float] = {}
        for i in self.active_indices:
            n_i = self.discounted_counts[i]
            if n_i <= 1e-12:
                scores[i] = math.inf
            else:
                mean_i = self.discounted_reward_sums[i] / n_i
                bonus_i = self.config.ucb_c * math.sqrt(log_total / n_i)
                scores[i] = mean_i + bonus_i
        return scores

    def _best_ucb_arms(self, scores: Mapping[int, float]) -> List[int]:
        """Return active arm indices tied for the maximum UCB score."""
        max_score = max(scores.values())
        if math.isinf(max_score):
            return [i for i in self.active_indices if math.isinf(scores[i])]
        return [i for i in self.active_indices if abs(scores[i] - max_score) <= 1e-12]

    def select_arm(self) -> int:
        """Select the next model index according to the configured bandit policy."""
        if len(self.active_indices) == 1:
            chosen = self.active_indices[0]
            self.selected_counts[chosen] += 1
            self.total_selections += 1
            return chosen

        warmup = self.config.warmup_pulls_per_model
        if warmup > 0:
            under_warmed = [i for i in self.active_indices if self.selected_counts[i] < warmup]
            if under_warmed:
                chosen = min(under_warmed, key=lambda i: (self.selected_counts[i], i))
                self.selected_counts[chosen] += 1
                self.total_selections += 1
                return chosen

        k = len(self.active_indices)
        floor_mass = min(1.0, self.config.min_weight * k)
        if floor_mass > 0.0 and self._rng.random() < floor_mass:
            chosen = self._rng.choice(self.active_indices)
        elif self.config.strategy == "discounted_ucb1":
            scores = self._ucb_scores()
            best_arms = self._best_ucb_arms(scores)
            chosen = best_arms[0] if len(best_arms) == 1 else self._rng.choice(best_arms)
        else:
            alphas = self.alphas
            betas = self.betas
            rng = self._rng
            max_sample = -1.0
            sample_best_arms: List[int] = []
            for i in self.active_indices:
                sample = rng.betavariate(alphas[i], betas[i])
                if sample > max_sample:
                    max_sample = sample
                    sample_best_arms = [i]
                elif sample == max_sample:
                    sample_best_arms.append(i)
            chosen = (
                sample_best_arms[0] if len(sample_best_arms) == 1 else rng.choice(sample_best_arms)
            )

        self.selected_counts[chosen] += 1
        self.total_selections += 1
        return chosen

    def update(self, arm_index: int, reward: float) -> float:
        """Record an observed reward for ``arm_index`` and decay older observations.

        Non-finite or boolean rewards are sanitized to ``0.0`` and all finite
        values are clipped to ``[0.0, 1.0]``. Returns the sanitized reward.
        """
        if isinstance(arm_index, bool) or not isinstance(arm_index, int):
            raise ValueError(f"arm_index must be an integer, got {arm_index!r}")
        if arm_index not in self._active_set:
            raise ValueError(
                f"arm_index {arm_index} is not an active model index "
                f"(active: {list(self.active_indices)})"
            )

        sanitized = _finite_float_or_none(reward)
        if sanitized is None:
            sanitized = 0.0
        else:
            sanitized = min(1.0, max(0.0, sanitized))

        gamma = self.config.discount_factor
        one_minus_gamma = 1.0 - gamma
        a0 = self.config.prior_alpha
        b0 = self.config.prior_beta
        for i in self.active_indices:
            self.discounted_counts[i] *= gamma
            self.discounted_reward_sums[i] *= gamma
            # Convex-combination decay avoids floating-point cancellation when a
            # checkpoint is resumed with a larger prior_alpha / prior_beta.
            decayed_alpha = one_minus_gamma * a0 + gamma * self.alphas[i]
            decayed_beta = one_minus_gamma * b0 + gamma * self.betas[i]
            self.alphas[i] = decayed_alpha if math.isfinite(decayed_alpha) else _MAX_FLOAT
            self.betas[i] = decayed_beta if math.isfinite(decayed_beta) else _MAX_FLOAT

        self.discounted_counts[arm_index] += 1.0
        self.discounted_reward_sums[arm_index] += sanitized
        updated_alpha = self.alphas[arm_index] + sanitized
        updated_beta = self.betas[arm_index] + (1.0 - sanitized)
        self.alphas[arm_index] = updated_alpha if math.isfinite(updated_alpha) else _MAX_FLOAT
        self.betas[arm_index] = updated_beta if math.isfinite(updated_beta) else _MAX_FLOAT
        self.raw_pulls[arm_index] += 1
        self.raw_reward_sums[arm_index] += sanitized
        self.last_rewards[arm_index] = sanitized
        self.total_updates += 1
        return sanitized

    def get_selection_probabilities(self) -> List[float]:
        """Return current selection probabilities over all configured models.

        Never disturbs the scheduler's internal RNG. For ``discounted_thompson``,
        probabilities are estimated with a local fixed-seed Monte Carlo pass and
        mixed with the exact ``min_weight`` floor.
        """
        n = len(self.model_names)
        probs = [0.0] * n
        k = len(self.active_indices)
        if k == 1:
            probs[self.active_indices[0]] = 1.0
            return probs

        floor = self.config.min_weight
        remaining = max(0.0, 1.0 - floor * k)
        for i in self.active_indices:
            probs[i] = floor

        if remaining <= 0.0:
            total = sum(probs)
            return [p / total for p in probs]

        if self.config.strategy == "discounted_ucb1":
            scores = self._ucb_scores()
            best_arms = self._best_ucb_arms(scores)
            share = remaining / len(best_arms)
            for i in best_arms:
                probs[i] += share
        else:
            active = self.active_indices
            alphas = self.alphas
            betas = self.betas
            a0 = alphas[active[0]]
            b0 = betas[active[0]]
            if all(alphas[i] == a0 and betas[i] == b0 for i in active[1:]):
                probs_i = floor + remaining / k
                for i in active:
                    probs[i] = probs_i
            else:
                probe_rng = np.random.Generator(np.random.SFC64(0))
                if k == 2:
                    i0, i1 = active
                    best = probe_rng.beta(a0, b0, size=_THOMPSON_PROB_SAMPLES)
                    cand = probe_rng.beta(alphas[i1], betas[i1], size=_THOMPSON_PROB_SAMPLES)
                    wins1 = int(np.count_nonzero(cand > best))
                    wins0 = _THOMPSON_PROB_SAMPLES - wins1
                    probs[i0] += remaining * (wins0 / _THOMPSON_PROB_SAMPLES)
                    probs[i1] += remaining * (wins1 / _THOMPSON_PROB_SAMPLES)
                else:
                    alpha_arr = np.fromiter((alphas[i] for i in active), dtype=np.float64, count=k)
                    beta_arr = np.fromiter((betas[i] for i in active), dtype=np.float64, count=k)
                    samples = probe_rng.beta(alpha_arr, beta_arr, size=(_THOMPSON_PROB_SAMPLES, k))
                    counts = np.bincount(np.argmax(samples, axis=1), minlength=k).tolist()
                    for pos, arm_idx in enumerate(active):
                        probs[arm_idx] += remaining * (counts[pos] / _THOMPSON_PROB_SAMPLES)

        return probs

    def get_arm_stats(self) -> List[Dict[str, Any]]:
        """Return JSON-serializable per-model statistics for logging and traces."""
        probs = self.get_selection_probabilities()
        ucb_scores = self._ucb_scores() if self.config.strategy == "discounted_ucb1" else None
        stats: List[Dict[str, Any]] = []
        for i, name in enumerate(self.model_names):
            active = i in self._active_set
            pulls = self.raw_pulls[i]
            mean_reward = self.raw_reward_sums[i] / pulls if pulls > 0 else 0.0
            disc_n = self.discounted_counts[i]
            disc_mean = self.discounted_reward_sums[i] / disc_n if disc_n > 1e-12 else 0.0
            entry: Dict[str, Any] = {
                "index": i,
                "name": name,
                "active": active,
                "static_weight": self.static_weights[i],
                "selection_probability": probs[i],
                "selected_count": self.selected_counts[i],
                "pulls": pulls,
                "mean_reward": mean_reward,
                "discounted_pulls": disc_n,
                "discounted_mean_reward": disc_mean,
                "last_reward": self.last_rewards[i],
            }
            if active:
                if self.config.strategy == "discounted_ucb1":
                    ucb_val = ucb_scores[i] if ucb_scores is not None else math.inf
                    entry["ucb_score"] = ucb_val if math.isfinite(ucb_val) else None
                else:
                    alpha = self.alphas[i]
                    beta = self.betas[i]
                    entry["alpha"] = alpha
                    entry["beta"] = beta
                    entry["posterior_mean"] = _safe_positive_ratio(alpha, beta)
            stats.append(entry)
        return stats

    def get_summary(self) -> Dict[str, Any]:
        """Return a JSON-serializable snapshot of scheduler configuration and arm stats."""
        warmup = self.config.warmup_pulls_per_model
        in_warmup = warmup > 0 and any(
            self.selected_counts[i] < warmup for i in self.active_indices
        )
        return {
            "strategy": self.config.strategy,
            "discount_factor": self.config.discount_factor,
            "min_weight": self.config.min_weight,
            "total_selections": self.total_selections,
            "total_updates": self.total_updates,
            "in_warmup": in_warmup,
            "arms": self.get_arm_stats(),
        }

    def format_status(self) -> str:
        """Return a concise single-line status string suitable for INFO logging."""
        arms = self.get_arm_stats()
        parts = []
        for arm in arms:
            if not arm["active"]:
                continue
            parts.append(
                f"{arm['name']}#{arm['index']}: "
                f"p={arm['selection_probability']:.2f} "
                f"pulls={arm['pulls']} "
                f"disc_mean={arm['discounted_mean_reward']:.3f}"
            )
        return (
            f"Adaptive ensemble [{self.config.strategy}] "
            f"(updates={self.total_updates}): " + " | ".join(parts)
        )

    def get_state(self) -> Dict[str, Any]:
        """Serialize complete scheduler state (including RNG) to a JSON-safe dict."""
        version, internal, gauss_next = self._rng.getstate()
        return {
            "version": _STATE_VERSION,
            "strategy": self.config.strategy,
            "model_names": list(self.model_names),
            "active_indices": list(self.active_indices),
            "selected_counts": list(self.selected_counts),
            "raw_pulls": list(self.raw_pulls),
            "raw_reward_sums": list(self.raw_reward_sums),
            "last_rewards": list(self.last_rewards),
            "discounted_counts": list(self.discounted_counts),
            "discounted_reward_sums": list(self.discounted_reward_sums),
            "alphas": list(self.alphas),
            "betas": list(self.betas),
            "total_selections": self.total_selections,
            "total_updates": self.total_updates,
            "rng_state": [version, list(internal), gauss_next],
        }

    def set_state(self, state: Mapping[str, Any]) -> None:
        """Restore checkpointed scheduler state; any corrupt or mismatched input raises ValueError.

        Validation runs completely before mutating instance state so a failed
        load never leaves the scheduler half-restored.
        """
        if not isinstance(state, Mapping):
            raise ValueError("bandit state must be a mapping")

        version = state.get("version")
        if isinstance(version, bool) or version != _STATE_VERSION:
            raise ValueError(
                f"unsupported bandit state version: expected {_STATE_VERSION}, got {version!r}"
            )

        strategy = state.get("strategy")
        if strategy != self.config.strategy:
            raise ValueError(
                f"bandit state strategy mismatch: checkpoint has {strategy!r}, "
                f"config has {self.config.strategy!r}"
            )

        saved_names = state.get("model_names")
        if not isinstance(saved_names, list) or tuple(saved_names) != self.model_names:
            raise ValueError(
                f"bandit state model_names mismatch: checkpoint has {saved_names!r}, "
                f"config has {list(self.model_names)!r}"
            )

        saved_active = state.get("active_indices")
        if (
            not isinstance(saved_active, list)
            or any(isinstance(idx, bool) or not isinstance(idx, int) for idx in saved_active)
            or tuple(saved_active) != self.active_indices
        ):
            raise ValueError(
                f"bandit state active_indices mismatch: checkpoint has {saved_active!r}, "
                f"config has {list(self.active_indices)!r}"
            )

        n = len(self.model_names)

        def _check_int_list(key: str) -> List[int]:
            vals = state.get(key)
            if not isinstance(vals, list) or len(vals) != n:
                raise ValueError(f"bandit state '{key}' must be a list of length {n}")
            out: List[int] = []
            for v in vals:
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    raise ValueError(f"bandit state '{key}' entries must be non-negative ints")
                out.append(v)
            return out

        def _check_float_list(key: str, *, positive_for_active: bool = False) -> List[float]:
            vals = state.get(key)
            if not isinstance(vals, list) or len(vals) != n:
                raise ValueError(f"bandit state '{key}' must be a list of length {n}")
            out: List[float] = []
            for idx, v in enumerate(vals):
                fv = _finite_float_or_none(v)
                if fv is None or fv < 0.0:
                    raise ValueError(
                        f"bandit state '{key}' entries must be finite non-negative numbers"
                    )
                if positive_for_active and idx in self._active_set and fv <= 0.0:
                    raise ValueError(
                        f"bandit state '{key}[{idx}]' must be strictly positive for active arm"
                    )
                out.append(fv)
            return out

        selected_counts = _check_int_list("selected_counts")
        raw_pulls = _check_int_list("raw_pulls")
        raw_reward_sums = _check_float_list("raw_reward_sums")
        discounted_counts = _check_float_list("discounted_counts")
        discounted_reward_sums = _check_float_list("discounted_reward_sums")
        alphas = _check_float_list("alphas", positive_for_active=True)
        betas = _check_float_list("betas", positive_for_active=True)

        for idx in range(n):
            if discounted_reward_sums[idx] > discounted_counts[idx] + 1e-6:
                raise ValueError(
                    f"bandit state discounted_reward_sums[{idx}] exceeds discounted_counts[{idx}]"
                )
            if raw_reward_sums[idx] > raw_pulls[idx] + 1e-6:
                raise ValueError(f"bandit state raw_reward_sums[{idx}] exceeds raw_pulls[{idx}]")

        saved_last = state.get("last_rewards")
        if not isinstance(saved_last, list) or len(saved_last) != n:
            raise ValueError(f"bandit state 'last_rewards' must be a list of length {n}")
        last_rewards: List[Optional[float]] = []
        for v in saved_last:
            if v is None:
                last_rewards.append(None)
            else:
                fv = _finite_float_or_none(v)
                if fv is None or not (0.0 <= fv <= 1.0):
                    raise ValueError("bandit state 'last_rewards' entries must be null or in [0,1]")
                last_rewards.append(fv)

        total_selections = state.get("total_selections")
        if (
            isinstance(total_selections, bool)
            or not isinstance(total_selections, int)
            or total_selections < 0
        ):
            raise ValueError("bandit state 'total_selections' must be a non-negative int")

        total_updates = state.get("total_updates")
        if (
            isinstance(total_updates, bool)
            or not isinstance(total_updates, int)
            or total_updates < 0
        ):
            raise ValueError("bandit state 'total_updates' must be a non-negative int")

        rng_state = _validate_rng_state(state.get("rng_state"))
        # Validate with a scratch RNG before committing.
        probe = random.Random()
        try:
            probe.setstate(rng_state)
        except (TypeError, ValueError, OverflowError, IndexError) as exc:
            raise ValueError(f"invalid bandit RNG state: {exc}") from exc

        # Commit atomically
        self.selected_counts = selected_counts
        self.raw_pulls = raw_pulls
        self.raw_reward_sums = raw_reward_sums
        self.last_rewards = last_rewards
        self.discounted_counts = discounted_counts
        self.discounted_reward_sums = discounted_reward_sums
        self.alphas = alphas
        self.betas = betas
        self.total_selections = total_selections
        self.total_updates = total_updates
        self._rng.setstate(rng_state)

    def save_state(self, path: Union[str, os.PathLike]) -> None:
        """Atomically write scheduler state as strict JSON (rejecting NaN/Infinity)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.get_state(), indent=2, allow_nan=False)
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".bandit_state_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def load_state(self, path: Union[str, os.PathLike]) -> None:
        """Load and validate scheduler state from a JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.set_state(data)
