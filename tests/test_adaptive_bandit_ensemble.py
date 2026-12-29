"""Comprehensive tests for the opt-in adaptive multi-armed bandit LLM ensemble scheduler."""

import asyncio
import json
import math
import os
import shutil
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("OPENAI_API_KEY", "test")

from openevolve import process_parallel as process_parallel_module
from openevolve.config import (
    AdaptiveEnsembleConfig,
    Config,
    DatabaseConfig,
    EvaluatorConfig,
    EvolutionTraceConfig,
    LLMConfig,
    LLMModelConfig,
    PromptConfig,
)
from openevolve.controller import OpenEvolve
from openevolve.database import Program, ProgramDatabase
from openevolve.llm.bandit import BanditEnsembleScheduler, compute_bandit_reward
from openevolve.llm.base import LLMInterface
from openevolve.llm.ensemble import LLMEnsemble
from openevolve.process_parallel import ProcessParallelController

_WORKER_GLOBALS = (
    "_worker_config",
    "_worker_evaluation_file",
    "_worker_evaluator",
    "_worker_llm_ensemble",
    "_worker_prompt_sampler",
    "_worker_event_loop",
    "_worker_embedding_client",
    "_worker_novelty_llm",
)
_MISSING = object()


class _RecordingMockLLM(LLMInterface):
    """Offline mock LLM client that records calls and returns scripted responses."""

    def __init__(self, model_name: str, response_text: str, tokens: int = 100):
        self.model = model_name
        self.response_text = response_text
        self.tokens = tokens
        self.calls: List[Dict[str, Any]] = []
        self.last_usage: Dict[str, Any] | None = None

    async def generate(self, prompt: str, **kwargs) -> str:
        self.calls.append({"prompt": prompt, "kwargs": dict(kwargs)})
        self.last_usage = {
            "prompt_tokens": self.tokens // 2,
            "completion_tokens": self.tokens - self.tokens // 2,
            "total_tokens": self.tokens,
            "model": self.model,
        }
        return self.response_text

    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:
        self.calls.append({"system": system_message, "messages": messages, "kwargs": dict(kwargs)})
        self.last_usage = {
            "prompt_tokens": self.tokens // 2,
            "completion_tokens": self.tokens - self.tokens // 2,
            "total_tokens": self.tokens,
            "model": self.model,
        }
        return self.response_text


class _E2EOfflineClient(LLMInterface):
    """Picklable offline client used in real ProcessPoolExecutor end-to-end tests."""

    def __init__(self, model_name: str, mode: str, tokens: int = 200):
        self.model = model_name
        self.mode = mode
        self.tokens = tokens
        self.last_usage: Dict[str, Any] | None = None
        self._step = 0

    async def generate(self, prompt: str, **kwargs) -> str:
        return await self.generate_with_context("", [{"role": "user", "content": prompt}], **kwargs)

    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:
        self._step += 1
        self.last_usage = {
            "prompt_tokens": self.tokens // 2,
            "completion_tokens": self.tokens - self.tokens // 2,
            "total_tokens": self.tokens,
            "model": self.model,
        }
        if self.mode == "broken":
            # Produces malformed diff that never parses
            return "Sorry, I cannot edit this code."

        # Extract current VALUE from the user prompt so we can produce a valid SEARCH/REPLACE diff
        user_msg = messages[-1]["content"] if messages else ""
        current_val = 0
        for line in user_msg.splitlines():
            stripped = line.strip()
            if stripped.startswith("VALUE = "):
                try:
                    current_val = int(stripped.split("=", 1)[1].strip())
                except ValueError:
                    pass

        if self.mode == "nan":
            return (
                "<<<<<<< SEARCH\n"
                f"VALUE = {current_val}\n"
                "=======\n"
                "VALUE = float('nan')\n"
                ">>>>>>> REPLACE\n"
            )
        if self.mode == "mediocre":
            new_val = current_val + 1
        else:  # "strong"
            new_val = current_val + 5
        return (
            "<<<<<<< SEARCH\n"
            f"VALUE = {current_val}\n"
            "=======\n"
            f"VALUE = {new_val}\n"
            ">>>>>>> REPLACE\n"
        )


def _make_e2e_client(mode: str, tokens: int = 200):
    def _factory(model_cfg: LLMModelConfig) -> LLMInterface:
        return _E2EOfflineClient(model_cfg.name, mode=mode, tokens=tokens)

    return _factory


def _make_models(weights=(0.5, 0.5), names=None, seed=42):
    names = names or [f"model-{i}" for i in range(len(weights))]
    return [
        LLMModelConfig(
            name=name,
            weight=weight,
            random_seed=seed,
            init_client=lambda cfg: _RecordingMockLLM(cfg.name, "ok"),
        )
        for name, weight in zip(names, weights, strict=True)
    ]


class TestStaticDefaultRegression(unittest.TestCase):
    """Opt-in disabled (None or strategy='static') must stay byte-for-byte identical."""

    def test_llm_config_adaptive_ensemble_is_last_field(self):
        field_names = [f.name for f in fields(LLMConfig)]
        self.assertEqual(field_names[-1], "adaptive_ensemble")

    def test_static_default_matches_legacy_sequence_and_rng_state(self):
        models_a = _make_models(weights=(0.2, 0.5, 0.3), seed=77)
        models_b = _make_models(weights=(0.2, 0.5, 0.3), seed=77)
        models_c = _make_models(weights=(0.2, 0.5, 0.3), seed=77)

        legacy = LLMEnsemble(models_a)
        explicit_none = LLMEnsemble(models_b, adaptive_config=None)
        explicit_static = LLMEnsemble(
            models_c, adaptive_config=AdaptiveEnsembleConfig(strategy="static")
        )

        self.assertIsNone(legacy.bandit_scheduler)
        self.assertIsNone(explicit_none.bandit_scheduler)
        self.assertIsNone(explicit_static.bandit_scheduler)
        self.assertIsNone(legacy.get_bandit_stats())
        self.assertIsNone(legacy.get_bandit_state())
        self.assertIsNone(legacy.record_outcome(0, 1.0))

        seq_a = [legacy._sample_index() for _ in range(100)]
        seq_b = [explicit_none._sample_index() for _ in range(100)]
        seq_c = [explicit_static._sample_index() for _ in range(100)]

        self.assertEqual(seq_a, seq_b)
        self.assertEqual(seq_a, seq_c)
        self.assertEqual(legacy.random_state.getstate(), explicit_none.random_state.getstate())
        self.assertEqual(legacy.random_state.getstate(), explicit_static.random_state.getstate())

    def test_static_ensemble_rejects_set_bandit_state(self):
        ensemble = LLMEnsemble(_make_models())
        with self.assertRaisesRegex(ValueError, "static LLMEnsemble"):
            ensemble.set_bandit_state({})


class TestConfigValidation(unittest.TestCase):
    """Strict validation of AdaptiveEnsembleConfig and Config.from_dict."""

    def test_invalid_strategy_rejected(self):
        for bad in ("epsilon_greedy", "", "UCB1", 123, None):
            with self.subTest(strategy=bad):
                with self.assertRaisesRegex(ValueError, "strategy"):
                    AdaptiveEnsembleConfig(strategy=bad)  # type: ignore[arg-type]

    def test_discount_factor_bounds(self):
        self.assertEqual(AdaptiveEnsembleConfig(discount_factor=1.0).discount_factor, 1.0)
        self.assertAlmostEqual(AdaptiveEnsembleConfig(discount_factor=0.01).discount_factor, 0.01)
        for bad in (0.0, -0.5, 1.0001, float("nan"), float("inf"), float("-inf"), True, "0.9"):
            with self.subTest(discount_factor=bad):
                with self.assertRaisesRegex(ValueError, "discount_factor"):
                    AdaptiveEnsembleConfig(discount_factor=bad)  # type: ignore[arg-type]

    def test_min_weight_bounds_and_active_arm_limit(self):
        for bad in (-0.01, 1.01, float("nan"), float("inf"), False):
            with self.subTest(min_weight=bad):
                with self.assertRaisesRegex(ValueError, "min_weight"):
                    AdaptiveEnsembleConfig(min_weight=bad)  # type: ignore[arg-type]

        # 3 active models: min_weight = 0.4 > 1/3 must fail
        with self.assertRaisesRegex(ValueError, "exceeds 1 / 3"):
            Config.from_dict(
                {
                    "llm": {
                        "models": [
                            {"name": "a", "weight": 1.0},
                            {"name": "b", "weight": 1.0},
                            {"name": "c", "weight": 1.0},
                        ],
                        "adaptive_ensemble": {
                            "strategy": "discounted_ucb1",
                            "min_weight": 0.4,
                        },
                    }
                }
            )

        # 2 active models + 1 disabled (weight=0): min_weight = 0.5 == 1/2 is valid
        cfg = Config.from_dict(
            {
                "llm": {
                    "models": [
                        {"name": "a", "weight": 1.0},
                        {"name": "b", "weight": 1.0},
                        {"name": "disabled", "weight": 0.0},
                    ],
                    "adaptive_ensemble": {
                        "strategy": "discounted_thompson",
                        "min_weight": 0.5,
                    },
                }
            }
        )
        self.assertEqual(cfg.llm.adaptive_ensemble.min_weight, 0.5)

        # Exact 1/3 for 3 active models is valid
        cfg3 = Config.from_dict(
            {
                "llm": {
                    "models": [{"name": n, "weight": 1.0} for n in ("a", "b", "c")],
                    "adaptive_ensemble": {
                        "strategy": "discounted_ucb1",
                        "min_weight": 1.0 / 3.0,
                    },
                }
            }
        )
        self.assertAlmostEqual(cfg3.llm.adaptive_ensemble.min_weight, 1.0 / 3.0)

        # rebuild_models also validates min_weight
        cfg_rebuild = LLMConfig(
            primary_model="a",
            secondary_model="b",
            adaptive_ensemble=AdaptiveEnsembleConfig(strategy="discounted_ucb1", min_weight=0.4),
        )
        cfg_rebuild.adaptive_ensemble.min_weight = 0.6
        with self.assertRaisesRegex(ValueError, "exceeds 1 / 2"):
            cfg_rebuild.rebuild_models()

    def test_negative_and_invalid_numeric_parameters_rejected(self):
        invalid_cases = [
            {"warmup_pulls_per_model": -1},
            {"warmup_pulls_per_model": 1.5},
            {"warmup_pulls_per_model": True},
            {"ucb_c": -0.1},
            {"ucb_c": float("nan")},
            {"prior_alpha": 0.0},
            {"prior_alpha": -1.0},
            {"prior_beta": 0.0},
            {"valid_reward": -0.1},
            {"improvement_weight": -0.1},
            {"valid_reward": 0.0, "improvement_weight": 0.0},
            {"improvement_scale": 0.0},
            {"improvement_scale": -0.5},
            {"cost_penalty_weight": -0.1},
            {"token_cost_scale": 0.0},
            {"latency_penalty_weight": -0.1},
            {"latency_cost_scale": 0.0},
            {"seed": True},
            {"seed": 1.5},
        ]
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    AdaptiveEnsembleConfig(**kwargs)  # type: ignore[arg-type]

    def test_unknown_keys_and_bad_type_in_from_dict_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown llm.adaptive_ensemble keys: bogus_key"):
            Config.from_dict(
                {
                    "llm": {
                        "models": [{"name": "a", "weight": 1.0}],
                        "adaptive_ensemble": {
                            "strategy": "discounted_ucb1",
                            "bogus_key": 123,
                        },
                    }
                }
            )
        with self.assertRaisesRegex(ValueError, "mapping or null"):
            Config.from_dict(
                {
                    "llm": {
                        "models": [{"name": "a", "weight": 1.0}],
                        "adaptive_ensemble": "discounted_ucb1",
                    }
                }
            )

    def test_invalid_adaptive_config_fails_before_initializing_clients(self):
        initialized = []

        def init_client(cfg):
            initialized.append(cfg.name)
            return _RecordingMockLLM(cfg.name, "ok")

        models = [
            LLMModelConfig(name="a", weight=1.0, init_client=init_client),
            LLMModelConfig(name="b", weight=1.0, init_client=init_client),
        ]
        bad_cfg = AdaptiveEnsembleConfig(strategy="discounted_ucb1", min_weight=0.6)
        with self.assertRaisesRegex(ValueError, "exceeds 1 / 2"):
            LLMEnsemble(models, adaptive_config=bad_cfg)
        self.assertEqual(initialized, [])

    def test_worker_config_serialization_round_trips_adaptive_ensemble(self):
        saved = {name: getattr(process_parallel_module, name, _MISSING) for name in _WORKER_GLOBALS}
        try:
            config = Config.from_dict(
                {
                    "llm": {
                        "models": [
                            {"name": "m0", "weight": 0.6},
                            {"name": "m1", "weight": 0.4},
                        ],
                        "adaptive_ensemble": {
                            "strategy": "discounted_thompson",
                            "discount_factor": 0.9,
                            "min_weight": 0.1,
                            "warmup_pulls_per_model": 2,
                            "cost_penalty_weight": 0.15,
                            "seed": 99,
                        },
                    }
                }
            )
            controller = ProcessParallelController(
                config, "evaluator.py", ProgramDatabase(config.database)
            )
            serialized = controller._serialize_config(config)
            process_parallel_module._worker_init(serialized, "evaluator.py", None)
            worker_adaptive = process_parallel_module._worker_config.llm.adaptive_ensemble
            self.assertEqual(worker_adaptive, config.llm.adaptive_ensemble)
        finally:
            for name, val in saved.items():
                if val is _MISSING:
                    if hasattr(process_parallel_module, name):
                        delattr(process_parallel_module, name)
                else:
                    setattr(process_parallel_module, name, val)


class TestRewardShapingAndFaultTolerance(unittest.TestCase):
    """Bounded reward computation and immunity to NaN/inf/failed outcomes."""

    def test_invalid_and_non_finite_scores_yield_zero_reward(self):
        cfg = AdaptiveEnsembleConfig(strategy="discounted_ucb1")
        self.assertEqual(
            compute_bandit_reward(valid=False, parent_score=0.5, child_score=0.9, config=cfg), 0.0
        )
        for bad_child in (None, float("nan"), float("inf"), float("-inf"), True, "0.9", 10**400):
            with self.subTest(child_score=bad_child):
                r = compute_bandit_reward(
                    valid=True,
                    parent_score=0.5,
                    child_score=bad_child,  # type: ignore[arg-type]
                    config=cfg,
                )
                self.assertEqual(r, 0.0)

    def test_parent_non_finite_degrades_gracefully_to_valid_reward(self):
        cfg = AdaptiveEnsembleConfig(
            strategy="discounted_ucb1", valid_reward=0.25, improvement_weight=0.75
        )
        for bad_parent in (None, float("nan"), float("inf"), float("-inf"), False):
            r = compute_bandit_reward(
                valid=True,
                parent_score=bad_parent,  # type: ignore[arg-type]
                child_score=0.8,
                config=cfg,
            )
            self.assertAlmostEqual(r, 0.25)

    def test_monotonic_bounded_improvement_and_relative_scaling(self):
        cfg = AdaptiveEnsembleConfig(
            strategy="discounted_ucb1",
            valid_reward=0.25,
            improvement_weight=0.75,
            improvement_scale=0.1,
        )
        r_worse = compute_bandit_reward(valid=True, parent_score=0.5, child_score=0.4, config=cfg)
        r_same = compute_bandit_reward(valid=True, parent_score=0.5, child_score=0.5, config=cfg)
        r_small = compute_bandit_reward(valid=True, parent_score=0.5, child_score=0.55, config=cfg)
        r_large = compute_bandit_reward(valid=True, parent_score=0.5, child_score=0.8, config=cfg)
        r_huge = compute_bandit_reward(
            valid=True, parent_score=-1e308, child_score=1e308, config=cfg
        )
        self.assertAlmostEqual(r_worse, 0.25)
        self.assertAlmostEqual(r_same, 0.25)
        self.assertGreater(r_small, r_same)
        self.assertGreater(r_large, r_small)
        self.assertLessEqual(r_large, 1.0)
        self.assertAlmostEqual(r_huge, 1.0)

        # Relative scaling: -1000 -> -900 is a 10% gain (= improvement_scale), matching 0.5 -> 0.6
        r_big_scale = compute_bandit_reward(
            valid=True, parent_score=-1000.0, child_score=-900.0, config=cfg
        )
        r_unit_scale = compute_bandit_reward(
            valid=True, parent_score=0.5, child_score=0.6, config=cfg
        )
        self.assertAlmostEqual(r_big_scale, r_unit_scale, places=6)

    def test_cost_and_latency_penalties_with_safe_fallbacks(self):
        cfg = AdaptiveEnsembleConfig(
            strategy="discounted_ucb1",
            valid_reward=0.25,
            improvement_weight=0.75,
            cost_penalty_weight=0.3,
            token_cost_scale=1000.0,
            latency_penalty_weight=0.2,
            latency_cost_scale=10.0,
        )
        r_free = compute_bandit_reward(
            valid=True, parent_score=0.5, child_score=0.7, config=cfg, total_tokens=None
        )
        r_cheap = compute_bandit_reward(
            valid=True,
            parent_score=0.5,
            child_score=0.7,
            config=cfg,
            total_tokens=200,
            latency_seconds=1.0,
        )
        r_expensive = compute_bandit_reward(
            valid=True,
            parent_score=0.5,
            child_score=0.7,
            config=cfg,
            total_tokens=5000,
            latency_seconds=30.0,
        )
        self.assertGreater(r_free, r_cheap)
        self.assertGreater(r_cheap, r_expensive)
        self.assertGreaterEqual(r_expensive, 0.0)

        # Non-finite or negative usage falls back to zero penalty
        r_nan_cost = compute_bandit_reward(
            valid=True,
            parent_score=0.5,
            child_score=0.7,
            config=cfg,
            total_tokens=float("nan"),  # type: ignore[arg-type]
            latency_seconds=-5.0,
        )
        self.assertAlmostEqual(r_nan_cost, r_free)

    def test_scheduler_sanitizes_corrupt_rewards_without_poisoning(self):
        for strategy in ("discounted_ucb1", "discounted_thompson"):
            with self.subTest(strategy=strategy):
                sched = BanditEnsembleScheduler(
                    _make_models((0.5, 0.5)),
                    AdaptiveEnsembleConfig(strategy=strategy, seed=11),
                )
                self.assertEqual(sched.update(0, float("nan")), 0.0)
                self.assertEqual(sched.update(0, float("inf")), 0.0)
                self.assertEqual(sched.update(0, float("-inf")), 0.0)
                self.assertEqual(sched.update(0, True), 0.0)  # type: ignore[arg-type]
                self.assertEqual(sched.update(1, -2.5), 0.0)
                self.assertEqual(sched.update(1, 3.5), 1.0)

                for val in (
                    *sched.discounted_counts,
                    *sched.discounted_reward_sums,
                    *sched.alphas,
                    *sched.betas,
                    *sched.get_selection_probabilities(),
                ):
                    self.assertTrue(math.isfinite(val))
                self.assertAlmostEqual(sum(sched.get_selection_probabilities()), 1.0, places=9)


class TestBanditBehaviorAndRegimeShift(unittest.TestCase):
    """Warmup, disabled arms, duplicate names, exploration floor, and non-stationary shift."""

    def test_round_robin_warmup_under_parallel_batch_dispatch(self):
        cfg = AdaptiveEnsembleConfig(strategy="discounted_ucb1", warmup_pulls_per_model=2, seed=7)
        sched = BanditEnsembleScheduler(_make_models((0.5, 0.0, 0.3, 0.2)), cfg)
        # Active indices are 0, 2, 3 (index 1 has weight 0.0)
        # Simulate 6 parallel dispatches before any update completes:
        picks = [sched.select_arm() for _ in range(6)]
        self.assertEqual(picks, [0, 2, 3, 0, 2, 3])
        with self.assertRaisesRegex(ValueError, "not an active model index"):
            sched.update(1, 1.0)

    def test_duplicate_model_names_tracked_independently(self):
        models = _make_models(weights=(0.5, 0.5), names=["gpt-4o", "gpt-4o"])
        sched = BanditEnsembleScheduler(
            models,
            AdaptiveEnsembleConfig(
                strategy="discounted_ucb1",
                min_weight=0.05,
                warmup_pulls_per_model=1,
                seed=42,
            ),
        )
        self.assertEqual(sched.select_arm(), 0)
        self.assertEqual(sched.select_arm(), 1)
        for _ in range(15):
            sched.update(0, 0.05)
            sched.update(1, 0.95)
        probs = sched.get_selection_probabilities()
        self.assertGreater(probs[1], 0.85)
        self.assertAlmostEqual(probs[0], 0.05, places=6)

    def test_single_active_model(self):
        models = _make_models(weights=(0.0, 1.0, 0.0))
        sched = BanditEnsembleScheduler(
            models, AdaptiveEnsembleConfig(strategy="discounted_thompson", seed=3)
        )
        for _ in range(5):
            self.assertEqual(sched.select_arm(), 1)
            sched.update(1, 0.7)
        self.assertEqual(sched.get_selection_probabilities(), [0.0, 1.0, 0.0])

    def test_get_selection_probabilities_does_not_mutate_rng(self):
        for strategy in ("discounted_ucb1", "discounted_thompson"):
            with self.subTest(strategy=strategy):
                sched = BanditEnsembleScheduler(
                    _make_models((0.3, 0.3, 0.4)),
                    AdaptiveEnsembleConfig(strategy=strategy, seed=123),
                )
                for _ in range(6):
                    arm = sched.select_arm()
                    sched.update(arm, 0.5)
                before = sched._rng.getstate()
                probs = sched.get_selection_probabilities()
                after = sched._rng.getstate()
                self.assertEqual(before, after)
                self.assertAlmostEqual(sum(probs), 1.0, places=9)

    def test_non_stationary_regime_shift_both_strategies(self):
        """Arm 0 starts best, then degrades while arm 1 improves; both bandits shift rapidly."""
        for strategy in ("discounted_ucb1", "discounted_thompson"):
            with self.subTest(strategy=strategy):
                min_w = 0.05
                sched = BanditEnsembleScheduler(
                    _make_models((1.0, 1.0, 1.0), names=["armA", "armB", "armC"]),
                    AdaptiveEnsembleConfig(
                        strategy=strategy,
                        discount_factor=0.92,
                        min_weight=min_w,
                        warmup_pulls_per_model=2,
                        ucb_c=0.7,
                        seed=2026,
                    ),
                )
                env_rng = __import__("random").Random(100)

                # Phase 1: Arm 0 is clearly best (0.90 vs 0.15 vs 0.05)
                phase1_rates = [0.90, 0.15, 0.05]
                phase1_picks = []
                for _ in range(80):
                    arm = sched.select_arm()
                    phase1_picks.append(arm)
                    r = 1.0 if env_rng.random() < phase1_rates[arm] else 0.0
                    sched.update(arm, r)

                probs_p1 = sched.get_selection_probabilities()
                self.assertGreater(probs_p1[0], 0.70)
                for p in probs_p1:
                    self.assertGreaterEqual(p, min_w - 1e-9)
                self.assertGreater(phase1_picks[20:].count(0) / 60.0, 0.65)

                # Phase 2: Regime flip! Arm 0 degrades to 0.05, Arm 1 rises to 0.92
                phase2_rates = [0.05, 0.92, 0.10]
                phase2_picks = []
                for _ in range(120):
                    arm = sched.select_arm()
                    phase2_picks.append(arm)
                    r = 1.0 if env_rng.random() < phase2_rates[arm] else 0.0
                    sched.update(arm, r)

                probs_p2 = sched.get_selection_probabilities()
                self.assertGreater(probs_p2[1], 0.70)
                self.assertLess(probs_p2[0], 0.20)
                for p in probs_p2:
                    self.assertGreaterEqual(p, min_w - 1e-9)
                # Late window (last 60 steps of phase 2) strongly favors Arm 1
                self.assertGreater(phase2_picks[-60:].count(1) / 60.0, 0.70)
                # Exploration floor kept every arm sampled at least once in phase 2
                self.assertGreater(phase2_picks.count(2), 0)


class TestCheckpointStatePersistence(unittest.TestCase):
    """Exact state equivalence across save/load and strict corrupt-state rejection."""

    def test_save_and_resume_exact_equivalence(self):
        for strategy in ("discounted_ucb1", "discounted_thompson"):
            with self.subTest(strategy=strategy):
                models = _make_models((0.4, 0.3, 0.3), names=["m0", "m1", "m2"])
                cfg = AdaptiveEnsembleConfig(
                    strategy=strategy,
                    discount_factor=0.93,
                    min_weight=0.05,
                    warmup_pulls_per_model=2,
                    seed=31415,
                )
                orig = BanditEnsembleScheduler(models, cfg)
                reward_stream = [((i * 37) % 10) / 10.0 for i in range(80)]

                for r in reward_stream[:40]:
                    arm = orig.select_arm()
                    orig.update(arm, r)

                with tempfile.TemporaryDirectory() as tmp:
                    state_path = Path(tmp) / "bandit_state.json"
                    orig.save_state(state_path)

                    restored = BanditEnsembleScheduler(models, cfg)
                    restored.load_state(state_path)

                orig_picks = []
                restored_picks = []
                for r in reward_stream[40:]:
                    a1 = orig.select_arm()
                    a2 = restored.select_arm()
                    orig_picks.append(a1)
                    restored_picks.append(a2)
                    orig.update(a1, r)
                    restored.update(a2, r)

                self.assertEqual(orig_picks, restored_picks)
                self.assertEqual(orig.get_state(), restored.get_state())

    def test_thompson_resume_with_larger_prior_avoids_cancellation(self):
        """Resuming with a much larger prior must not suffer cancellation to <= 0."""
        models = _make_models((0.5, 0.5), names=["m0", "m1"])
        small_prior_cfg = AdaptiveEnsembleConfig(
            strategy="discounted_thompson",
            discount_factor=0.95,
            prior_alpha=0.1,
            prior_beta=0.1,
            warmup_pulls_per_model=0,
            seed=19,
        )
        orig = BanditEnsembleScheduler(models, small_prior_cfg)
        orig.update(0, 0.9)
        orig.update(1, 0.1)
        saved = orig.get_state()

        for gamma in (1.0, 0.95):
            with self.subTest(discount_factor=gamma):
                large_prior_cfg = AdaptiveEnsembleConfig(
                    strategy="discounted_thompson",
                    discount_factor=gamma,
                    prior_alpha=1e16,
                    prior_beta=1e16,
                    warmup_pulls_per_model=0,
                    seed=19,
                )
                resumed = BanditEnsembleScheduler(models, large_prior_cfg)
                resumed.set_state(saved)
                resumed.update(0, 0.5)
                resumed.update(1, 0.2)
                for idx in resumed.active_indices:
                    self.assertGreater(resumed.alphas[idx], 0.0)
                    self.assertGreater(resumed.betas[idx], 0.0)
                    self.assertTrue(math.isfinite(resumed.alphas[idx]))
                    self.assertTrue(math.isfinite(resumed.betas[idx]))
                # Must sample cleanly without betavariate ValueError
                for _ in range(10):
                    arm = resumed.select_arm()
                    self.assertIn(arm, (0, 1))
                self.assertAlmostEqual(sum(resumed.get_selection_probabilities()), 1.0, places=9)

    def test_corrupt_state_rejected_atomically(self):
        models = _make_models((0.5, 0.5), names=["m0", "m1"])
        cfg = AdaptiveEnsembleConfig(strategy="discounted_thompson", seed=7)
        sched = BanditEnsembleScheduler(models, cfg)
        a = sched.select_arm()
        sched.update(a, 0.8)
        valid_state = sched.get_state()

        corruptions = [
            ("not_a_dict", "bad"),
            ("bad_version", {**valid_state, "version": 2}),
            ("strategy_mismatch", {**valid_state, "strategy": "discounted_ucb1"}),
            ("model_names_mismatch", {**valid_state, "model_names": ["m0", "other"]}),
            ("active_indices_mismatch", {**valid_state, "active_indices": [0]}),
            ("negative_pulls", {**valid_state, "raw_pulls": [-1, 0]}),
            ("bool_pulls", {**valid_state, "raw_pulls": [True, 0]}),
            ("nan_discounted_counts", {**valid_state, "discounted_counts": [float("nan"), 0.0]}),
            ("reward_gt_count", {**valid_state, "discounted_reward_sums": [5.0, 0.0]}),
            ("zero_alpha_active", {**valid_state, "alphas": [0.0, 1.0]}),
            ("bad_last_reward", {**valid_state, "last_rewards": [1.5, None]}),
            ("rng_bad_version", {**valid_state, "rng_state": [2, [1] * 625, None]}),
            ("rng_all_zeros", {**valid_state, "rng_state": [3, [0] * 624 + [10], None]}),
            ("rng_bad_cursor", {**valid_state, "rng_state": [3, [1] * 624 + [625], None]}),
            ("rng_nan_gauss", {**valid_state, "rng_state": [3, [1] * 624 + [0], float("nan")]}),
        ]
        for label, bad_state in corruptions:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    sched.set_state(bad_state)  # type: ignore[arg-type]
                # Original state must remain intact after failed load
                self.assertEqual(sched.get_state(), valid_state)


class TestSingleProcessLLMEnsembleAdaptive(unittest.IsolatedAsyncioTestCase):
    """Direct single-process LLMEnsemble adaptive sampling and explicit model_index routing."""

    async def test_adaptive_generate_and_explicit_model_index_routing(self):
        clients = [_RecordingMockLLM("m0", "r0"), _RecordingMockLLM("m1", "r1")]
        models = [
            LLMModelConfig(name="m0", weight=0.5, init_client=lambda _c, cl=clients[0]: cl),
            LLMModelConfig(name="m1", weight=0.5, init_client=lambda _c, cl=clients[1]: cl),
        ]
        ensemble = LLMEnsemble(
            models,
            adaptive_config=AdaptiveEnsembleConfig(
                strategy="discounted_ucb1",
                min_weight=0.0,
                warmup_pulls_per_model=1,
                seed=5,
            ),
        )

        # Warmup selects 0 then 1
        out0 = await ensemble.generate("p0", temperature=0.1)
        self.assertEqual(out0, "r0")
        self.assertEqual(ensemble.last_model_index, 0)
        ensemble.record_outcome(0, 0.1)

        out1 = await ensemble.generate_with_context("sys", [{"role": "user", "content": "p1"}])
        self.assertEqual(out1, "r1")
        self.assertEqual(ensemble.last_model_index, 1)
        ensemble.record_outcome(1, 0.95)

        # Post-warmup with min_weight=0 picks arm 1
        out2 = await ensemble.generate("p2")
        self.assertEqual(out2, "r1")
        self.assertEqual(ensemble.last_model_index, 1)

        # Explicit model_index overrides selection and is NOT leaked to underlying client kwargs
        out_forced = await ensemble.generate_with_context(
            "sys", [{"role": "user", "content": "forced"}], model_index=0, max_tokens=32
        )
        self.assertEqual(out_forced, "r0")
        self.assertEqual(ensemble.last_model_index, 0)
        self.assertEqual(clients[0].calls[-1]["kwargs"], {"max_tokens": 32})

        with self.assertRaises(IndexError):
            await ensemble.generate("bad", model_index=5)
        with self.assertRaises(ValueError):
            await ensemble.generate("bad", model_index=True)  # type: ignore[arg-type]

        # Stats and state round-trip directly on LLMEnsemble
        stats = ensemble.get_bandit_stats()
        self.assertIsNotNone(stats)
        self.assertEqual(stats["total_updates"], 2)
        state = ensemble.get_bandit_state()
        self.assertIsNotNone(state)
        ensemble.set_bandit_state(state)
        self.assertEqual(ensemble.get_bandit_state(), state)


class TestEndToEndControllerAndProcessParallel(unittest.TestCase):
    """Offline end-to-end tests through both OpenEvolve and ProcessParallelController."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.program_path = os.path.join(self.tmp_dir, "init_prog.py")
        with open(self.program_path, "w", encoding="utf-8") as f:
            f.write(
                "# EVOLVE-BLOCK-START\n"
                "VALUE = 0\n"
                "# EVOLVE-BLOCK-END\n"
                "def get_value():\n"
                "    return VALUE\n"
            )

        self.eval_path = os.path.join(self.tmp_dir, "evaluator.py")
        with open(self.eval_path, "w", encoding="utf-8") as f:
            f.write(
                "import importlib.util, math\n"
                "def evaluate(program_path):\n"
                "    spec = importlib.util.spec_from_file_location('cand', program_path)\n"
                "    mod = importlib.util.module_from_spec(spec)\n"
                "    spec.loader.exec_module(mod)\n"
                "    val = mod.get_value()\n"
                "    if isinstance(val, float) and not math.isfinite(val):\n"
                "        return {'combined_score': float('nan')}\n"
                "    return {'combined_score': min(1.0, val / 100.0)}\n"
            )

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _build_config(self, strategy: str, *, include_nan_arm: bool = False) -> Config:
        models = [
            LLMModelConfig(
                name="broken-model",
                weight=0.34,
                init_client=_make_e2e_client("broken", tokens=150),
            ),
            LLMModelConfig(
                name="mediocre-model",
                weight=0.33,
                init_client=_make_e2e_client("mediocre", tokens=200),
            ),
            LLMModelConfig(
                name="strong-model",
                weight=0.33,
                init_client=_make_e2e_client("strong", tokens=250),
            ),
        ]
        if include_nan_arm:
            models[0] = LLMModelConfig(
                name="nan-model",
                weight=0.34,
                init_client=_make_e2e_client("nan", tokens=150),
            )
        adaptive = (
            None
            if strategy == "static"
            else AdaptiveEnsembleConfig(
                strategy=strategy,
                discount_factor=0.92,
                min_weight=0.05,
                warmup_pulls_per_model=1,
                ucb_c=0.5,
                seed=123,
            )
        )
        return Config(
            max_iterations=18,
            checkpoint_interval=6,
            random_seed=42,
            llm=LLMConfig(models=models, evaluator_models=models, adaptive_ensemble=adaptive),
            prompt=PromptConfig(use_template_stochasticity=False),
            database=DatabaseConfig(num_islands=2, in_memory=True, random_seed=42),
            evaluator=EvaluatorConfig(
                cascade_evaluation=False,
                parallel_evaluations=2,
                use_llm_feedback=False,
                timeout=30,
            ),
            evolution_trace=EvolutionTraceConfig(enabled=True, format="jsonl"),
        )

    def test_openevolve_e2e_bandit_checkpoint_resume_and_trace(self):
        for strategy in ("discounted_ucb1", "discounted_thompson"):
            with self.subTest(strategy=strategy):
                out_dir = os.path.join(self.tmp_dir, f"run_{strategy}")
                cfg = self._build_config(strategy)
                controller = OpenEvolve(
                    initial_program_path=self.program_path,
                    evaluation_file=self.eval_path,
                    config=cfg,
                    output_dir=out_dir,
                )
                best = asyncio.run(controller.run(iterations=18))
                self.assertIsNotNone(best)
                self.assertGreater(best.metrics["combined_score"], 0.0)

                stats = controller.get_bandit_stats()
                self.assertIsNotNone(stats)
                self.assertEqual(stats["strategy"], strategy)
                self.assertEqual(stats["total_updates"], 18)

                # Broken model should have 0 mean reward; strong model should dominate
                arms = {a["name"]: a for a in stats["arms"]}
                self.assertEqual(arms["broken-model"]["mean_reward"], 0.0)
                self.assertGreater(
                    arms["strong-model"]["discounted_mean_reward"],
                    arms["broken-model"]["discounted_mean_reward"],
                )
                self.assertGreater(
                    arms["strong-model"]["pulls"],
                    arms["broken-model"]["pulls"],
                )

                # Trace entries must include bandit observability fields
                trace_file = Path(out_dir) / "evolution_trace.jsonl"
                self.assertTrue(trace_file.exists())
                traces = [
                    json.loads(line)
                    for line in trace_file.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertGreater(len(traces), 0)
                for tr in traces:
                    meta = tr.get("metadata", {})
                    self.assertIn("bandit_arm_index", meta)
                    self.assertIn("bandit_reward", meta)
                    self.assertIn("bandit_selection_probabilities", meta)
                    self.assertGreaterEqual(meta["bandit_reward"], 0.0)
                    self.assertLessEqual(meta["bandit_reward"], 1.0)

                # Checkpoint must persist bandit_state.json
                ckpt_dir = Path(out_dir) / "checkpoints" / "checkpoint_18"
                bandit_file = ckpt_dir / "bandit_state.json"
                self.assertTrue(bandit_file.exists())
                saved_state = json.loads(bandit_file.read_text(encoding="utf-8"))
                self.assertEqual(saved_state["total_updates"], 18)

                # Resume from checkpoint: bandit state restores and continues seamlessly
                resumed_out = os.path.join(self.tmp_dir, f"resume_{strategy}")
                cfg2 = self._build_config(strategy)
                resumed = OpenEvolve(
                    initial_program_path=self.program_path,
                    evaluation_file=self.eval_path,
                    config=cfg2,
                    output_dir=resumed_out,
                )
                asyncio.run(resumed.run(iterations=6, checkpoint_path=str(ckpt_dir)))
                resumed_stats = resumed.get_bandit_stats()
                self.assertEqual(resumed_stats["total_updates"], 24)

    def test_legacy_checkpoint_without_bandit_state_loads_cleanly(self):
        out_static = os.path.join(self.tmp_dir, "run_static")
        cfg_static = self._build_config("static")
        static_ctrl = OpenEvolve(
            initial_program_path=self.program_path,
            evaluation_file=self.eval_path,
            config=cfg_static,
            output_dir=out_static,
        )
        asyncio.run(static_ctrl.run(iterations=6))
        ckpt_dir = Path(out_static) / "checkpoints" / "checkpoint_6"
        self.assertFalse((ckpt_dir / "bandit_state.json").exists())

        # Trace must NOT contain bandit keys when disabled
        trace_file = Path(out_static) / "evolution_trace.jsonl"
        traces = [
            json.loads(line)
            for line in trace_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for tr in traces:
            self.assertNotIn("bandit_reward", tr.get("metadata", {}))

        # Now resume that legacy checkpoint with adaptive bandit enabled
        out_bandit = os.path.join(self.tmp_dir, "resume_legacy_to_bandit")
        cfg_bandit = self._build_config("discounted_ucb1")
        bandit_ctrl = OpenEvolve(
            initial_program_path=self.program_path,
            evaluation_file=self.eval_path,
            config=cfg_bandit,
            output_dir=out_bandit,
        )
        asyncio.run(bandit_ctrl.run(iterations=6, checkpoint_path=str(ckpt_dir)))
        self.assertEqual(bandit_ctrl.get_bandit_stats()["total_updates"], 6)

    def test_corrupt_bandit_checkpoint_raises_value_error(self):
        out_dir = os.path.join(self.tmp_dir, "run_corrupt")
        cfg = self._build_config("discounted_ucb1")
        ctrl = OpenEvolve(
            initial_program_path=self.program_path,
            evaluation_file=self.eval_path,
            config=cfg,
            output_dir=out_dir,
        )
        asyncio.run(ctrl.run(iterations=6))
        ckpt_dir = Path(out_dir) / "checkpoints" / "checkpoint_6"
        (ckpt_dir / "bandit_state.json").write_text('{"version": 999}', encoding="utf-8")

        ctrl2 = OpenEvolve(
            initial_program_path=self.program_path,
            evaluation_file=self.eval_path,
            config=self._build_config("discounted_ucb1"),
            output_dir=os.path.join(self.tmp_dir, "run_corrupt_load"),
        )
        with self.assertRaisesRegex(ValueError, "Invalid checkpoint bandit state"):
            ctrl2._load_checkpoint(str(ckpt_dir))

    def test_process_parallel_standalone_handles_nan_fitness_safely(self):
        cfg = self._build_config("discounted_ucb1", include_nan_arm=True)
        db = ProgramDatabase(cfg.database)
        db.add(
            Program(
                id="seed",
                code=Path(self.program_path).read_text(encoding="utf-8"),
                language="python",
                metrics={"combined_score": 0.0},
                iteration_found=0,
            )
        )
        ppc = ProcessParallelController(cfg, self.eval_path, db)
        self.assertIsNotNone(ppc.bandit_scheduler)
        ppc.start()
        try:
            asyncio.run(ppc.run_evolution(start_iteration=1, max_iterations=9))
        finally:
            ppc.stop()

        stats = ppc.get_bandit_stats()
        self.assertEqual(stats["total_updates"], 9)
        arms = {a["name"]: a for a in stats["arms"]}
        # NaN fitness arm gets 0 reward and never poisons bandit state
        self.assertEqual(arms["nan-model"]["mean_reward"], 0.0)
        for arm in stats["arms"]:
            self.assertTrue(math.isfinite(arm["selection_probability"]))
            self.assertTrue(math.isfinite(arm["discounted_mean_reward"]))

    def test_process_parallel_records_zero_reward_on_rejection_and_timeout(self):
        from concurrent.futures import Future

        from openevolve.population import PopulationStrategy

        cfg = self._build_config("discounted_thompson")
        # Admit the initial seed, then reject every child after evaluation
        db = ProgramDatabase(
            cfg.database,
            population_strategy=PopulationStrategy(
                admit=lambda state, _cand, _island: len(state.programs) == 0
            ),
        )
        db.add(
            Program(
                id="seed",
                code=Path(self.program_path).read_text(encoding="utf-8"),
                language="python",
                metrics={"combined_score": 0.0},
                iteration_found=0,
            )
        )
        ppc = ProcessParallelController(cfg, self.eval_path, db)
        ppc.start()
        try:
            # First verify database admission rejection records 0 reward
            asyncio.run(ppc.run_evolution(start_iteration=1, max_iterations=4))
        finally:
            ppc.stop()

        stats = ppc.get_bandit_stats()
        self.assertEqual(stats["total_updates"], 4)
        self.assertTrue(all(a["mean_reward"] == 0.0 for a in stats["arms"]))
        self.assertEqual(ppc._pending_bandit_info, {})

        # Next verify FutureTimeoutError records 0 reward cleanly
        cfg2 = self._build_config("discounted_ucb1")
        cfg2.evaluator.result_timeout = 0.05
        db2 = ProgramDatabase(cfg2.database)
        db2.add(
            Program(
                id="seed",
                code=Path(self.program_path).read_text(encoding="utf-8"),
                language="python",
                metrics={"combined_score": 0.0},
                iteration_found=0,
            )
        )
        ppc2 = ProcessParallelController(cfg2, self.eval_path, db2)

        class _HangingExecutor:
            def submit(self, *_args, **_kwargs):
                return Future()  # Never completes -> triggers result_timeout

        ppc2.executor = _HangingExecutor()  # type: ignore[assignment]
        asyncio.run(ppc2.run_evolution(start_iteration=1, max_iterations=2))
        stats2 = ppc2.get_bandit_stats()
        self.assertEqual(stats2["total_updates"], 2)
        self.assertTrue(all(a["mean_reward"] == 0.0 for a in stats2["arms"]))
        self.assertEqual(ppc2._pending_bandit_info, {})

    def test_novelty_llm_calls_do_not_mutate_bandit_scheduler(self):
        """Parent-side novelty checks must never touch adaptive bandit state or RNG."""
        from openevolve.database import llm_judge_novelty

        def _novel_factory(model_cfg: LLMModelConfig) -> LLMInterface:
            return _RecordingMockLLM(model_cfg.name, "NOVEL\nMeaningfully different.")

        p1 = Program(id="p1", code="x = 1", language="python", metrics={"combined_score": 0.1})
        p2 = Program(id="p2", code="x = 2", language="python", metrics={"combined_score": 0.2})

        for strategy in ("discounted_ucb1", "discounted_thompson"):
            with self.subTest(strategy=strategy):
                models = [
                    LLMModelConfig(name="m0", weight=0.5, init_client=_novel_factory),
                    LLMModelConfig(name="m1", weight=0.5, init_client=_novel_factory),
                ]
                cfg = Config(
                    random_seed=42,
                    llm=LLMConfig(
                        models=models,
                        evaluator_models=models,
                        adaptive_ensemble=AdaptiveEnsembleConfig(
                            strategy=strategy,
                            discount_factor=0.95,
                            min_weight=0.05,
                            warmup_pulls_per_model=2,
                            seed=77,
                        ),
                    ),
                    database=DatabaseConfig(num_islands=1, in_memory=True, random_seed=42),
                )
                ctrl = OpenEvolve(
                    initial_program_path=self.program_path,
                    evaluation_file=self.eval_path,
                    config=cfg,
                    output_dir=os.path.join(self.tmp_dir, f"novelty_{strategy}"),
                )
                try:
                    self.assertIsNotNone(ctrl.bandit_scheduler)
                    self.assertIsNot(ctrl.database.novelty_llm, ctrl.llm_ensemble)
                    self.assertIsNone(ctrl.database.novelty_llm.bandit_scheduler)

                    state_before = ctrl.bandit_scheduler.get_state()

                    # Direct synchronous novelty check
                    self.assertTrue(llm_judge_novelty(p1, p2, ctrl.database.novelty_llm))

                    # Novelty check inside an active event loop (ThreadPoolExecutor branch)
                    async def _check_in_loop(novelty_llm: Any) -> bool:
                        return llm_judge_novelty(p1, p2, novelty_llm)

                    self.assertTrue(asyncio.run(_check_in_loop(ctrl.database.novelty_llm)))

                    # Bandit state (selected_counts, total_selections, total_updates, RNG)
                    # must remain completely untouched
                    self.assertEqual(ctrl.bandit_scheduler.get_state(), state_before)
                    self.assertEqual(ctrl.bandit_scheduler.selected_counts, [0, 0])
                    self.assertEqual(ctrl.bandit_scheduler.total_selections, 0)
                    self.assertEqual(ctrl.bandit_scheduler.total_updates, 0)
                finally:
                    ctrl.close()

        # Static default preserves legacy novelty_llm identity
        static_models = [
            LLMModelConfig(name="m0", weight=0.5, init_client=_novel_factory),
            LLMModelConfig(name="m1", weight=0.5, init_client=_novel_factory),
        ]
        static_ctrl = OpenEvolve(
            initial_program_path=self.program_path,
            evaluation_file=self.eval_path,
            config=Config(
                random_seed=42,
                llm=LLMConfig(models=static_models, evaluator_models=static_models),
                database=DatabaseConfig(num_islands=1, in_memory=True, random_seed=42),
            ),
            output_dir=os.path.join(self.tmp_dir, "novelty_static"),
        )
        try:
            self.assertIsNone(static_ctrl.bandit_scheduler)
            self.assertIs(static_ctrl.database.novelty_llm, static_ctrl.llm_ensemble)
        finally:
            static_ctrl.close()


if __name__ == "__main__":
    unittest.main()
