"""Tests for vectorized Thompson probability estimation and numerical overflow guards in bandit.py."""

import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from openevolve.config import AdaptiveEnsembleConfig, LLMModelConfig
from openevolve.llm.bandit import BanditEnsembleScheduler, compute_bandit_reward


def _make_models(weights, seed=42):
    return [
        LLMModelConfig(name=f"m{i}", weight=w, random_seed=seed, init_client=lambda _c: None)
        for i, w in enumerate(weights)
    ]


class TestBanditVectorizedThompson(unittest.TestCase):
    """Verify vectorized Thompson probability estimation, symmetry fast path, and RNG isolation."""

    def test_symmetric_arms_return_exact_uniform_probabilities(self):
        for weights in ((0.5, 0.5), (0.0, 0.4, 0.0, 0.6, 0.0), (1.0, 1.0, 1.0, 1.0, 1.0)):
            with self.subTest(weights=weights):
                k = sum(1 for w in weights if w > 0.0)
                cfg = AdaptiveEnsembleConfig(
                    strategy="discounted_thompson",
                    min_weight=0.05 if 0.05 * k < 1.0 else 0.0,
                    warmup_pulls_per_model=0,
                    seed=17,
                )
                sched = BanditEnsembleScheduler(_make_models(weights), cfg)
                rng_before = sched._rng.getstate()
                probs = sched.get_selection_probabilities()
                self.assertEqual(sched._rng.getstate(), rng_before)

                expected = 1.0 / k
                for idx, w in enumerate(weights):
                    if w > 0.0:
                        self.assertAlmostEqual(probs[idx], expected, places=12)
                    else:
                        self.assertEqual(probs[idx], 0.0)
                self.assertAlmostEqual(sum(probs), 1.0, places=12)

    def test_vectorized_probabilities_do_not_mutate_rng_and_match_reference(self):
        for k in (2, 3, 4, 8, 16):
            with self.subTest(k=k):
                weights = tuple(1.0 for _ in range(k))
                cfg = AdaptiveEnsembleConfig(
                    strategy="discounted_thompson",
                    discount_factor=0.95,
                    min_weight=0.01 if 0.01 * k < 1.0 else 0.0,
                    warmup_pulls_per_model=0,
                    seed=100 + k,
                )
                sched = BanditEnsembleScheduler(_make_models(weights), cfg)
                data_rng = random.Random(2026 + k)
                for _ in range(30 * k):
                    arm = data_rng.randrange(k)
                    sched.update(arm, data_rng.random())

                py_rng_before = random.getstate()
                sched_rng_before = sched._rng.getstate()
                probs_a = sched.get_selection_probabilities()
                probs_b = sched.get_selection_probabilities()
                self.assertEqual(probs_a, probs_b)
                self.assertEqual(sched._rng.getstate(), sched_rng_before)
                self.assertEqual(random.getstate(), py_rng_before)
                self.assertAlmostEqual(sum(probs_a), 1.0, places=9)

                # Compare against high-sample pure-Python reference estimate
                ref_rng = random.Random(999)
                n_ref = 4096
                ref_wins = [0] * k
                for _ in range(n_ref):
                    best_i = 0
                    best_v = -1.0
                    for i in range(k):
                        v = ref_rng.betavariate(sched.alphas[i], sched.betas[i])
                        if v > best_v:
                            best_v = v
                            best_i = i
                    ref_wins[best_i] += 1
                rem = max(0.0, 1.0 - cfg.min_weight * k)
                ref_probs = [cfg.min_weight + rem * (w / n_ref) for w in ref_wins]
                for p_opt, p_ref in zip(probs_a, ref_probs):
                    self.assertAlmostEqual(p_opt, p_ref, delta=0.05)

    def test_select_arm_matches_legacy_dict_implementation_bit_for_bit(self):
        for k in (2, 3, 5):
            with self.subTest(k=k):
                cfg = AdaptiveEnsembleConfig(
                    strategy="discounted_thompson",
                    discount_factor=0.92,
                    min_weight=0.05,
                    warmup_pulls_per_model=1,
                    seed=777 + k,
                )
                sched_opt = BanditEnsembleScheduler(_make_models([1.0] * k), cfg)
                sched_ref = BanditEnsembleScheduler(_make_models([1.0] * k), cfg)
                reward_rng = random.Random(55 + k)

                for _ in range(120):
                    a_opt = sched_opt.select_arm()
                    # Reference implementation using the original dict-based scan
                    if k == 1:
                        a_ref = 0
                    elif any(sched_ref.selected_counts[i] < 1 for i in range(k)):
                        under = [i for i in range(k) if sched_ref.selected_counts[i] < 1]
                        a_ref = min(under, key=lambda i: (sched_ref.selected_counts[i], i))
                        sched_ref.selected_counts[a_ref] += 1
                        sched_ref.total_selections += 1
                    elif sched_ref._rng.random() < min(1.0, 0.05 * k):
                        a_ref = sched_ref._rng.choice(sched_ref.active_indices)
                        sched_ref.selected_counts[a_ref] += 1
                        sched_ref.total_selections += 1
                    else:
                        samples = {
                            i: sched_ref._rng.betavariate(sched_ref.alphas[i], sched_ref.betas[i])
                            for i in sched_ref.active_indices
                        }
                        m = max(samples.values())
                        best = [i for i in sched_ref.active_indices if samples[i] == m]
                        a_ref = best[0] if len(best) == 1 else sched_ref._rng.choice(best)
                        sched_ref.selected_counts[a_ref] += 1
                        sched_ref.total_selections += 1

                    self.assertEqual(a_opt, a_ref)
                    self.assertEqual(sched_opt._rng.getstate(), sched_ref._rng.getstate())
                    r = reward_rng.random()
                    sched_opt.update(a_opt, r)
                    sched_ref.update(a_ref, r)


class TestBanditNumericalOverflowGuards(unittest.TestCase):
    """Verify overflow-safe posterior mean, reward shaping, and parameter updates."""

    def test_posterior_mean_does_not_overflow_for_huge_alpha_beta(self):
        cfg = AdaptiveEnsembleConfig(
            strategy="discounted_thompson",
            prior_alpha=1e308,
            prior_beta=1e308,
            min_weight=0.0,
            warmup_pulls_per_model=0,
            seed=5,
        )
        sched = BanditEnsembleScheduler(_make_models((0.5, 0.5)), cfg)
        sched.alphas[0] = 1e308
        sched.betas[0] = 1e308
        sched.alphas[1] = 1.2e308
        sched.betas[1] = 0.4e308

        stats = sched.get_arm_stats()
        self.assertAlmostEqual(stats[0]["posterior_mean"], 0.5, places=12)
        self.assertAlmostEqual(stats[1]["posterior_mean"], 0.75, places=12)
        # Summary must remain strict-JSON serializable
        encoded = json.dumps(sched.get_summary(), allow_nan=False)
        self.assertIn("posterior_mean", encoded)

    def test_compute_bandit_reward_does_not_overflow_huge_weight_sum(self):
        cfg = SimpleNamespace(
            valid_reward=1e308,
            improvement_weight=1e308,
            improvement_scale=0.1,
            cost_penalty_weight=0.0,
            token_cost_scale=10000.0,
            latency_penalty_weight=0.0,
            latency_cost_scale=60.0,
        )
        r_no_imp = compute_bandit_reward(valid=True, parent_score=0.5, child_score=0.5, config=cfg)
        r_big_imp = compute_bandit_reward(
            valid=True, parent_score=0.0, child_score=100.0, config=cfg
        )
        self.assertAlmostEqual(r_no_imp, 0.5, places=12)
        self.assertGreater(r_big_imp, 0.9)
        self.assertLessEqual(r_big_imp, 1.0)

    def test_update_clamps_beta_parameters_at_float_max(self):
        cfg = AdaptiveEnsembleConfig(
            strategy="discounted_thompson",
            discount_factor=1.0,
            prior_alpha=sys.float_info.max,
            prior_beta=sys.float_info.max,
            min_weight=0.0,
            warmup_pulls_per_model=0,
            seed=9,
        )
        sched = BanditEnsembleScheduler(_make_models((0.5, 0.5)), cfg)
        sched.update(0, 0.5)
        self.assertEqual(sched.alphas[0], sys.float_info.max)
        self.assertEqual(sched.betas[0], sys.float_info.max)
        self.assertTrue(math.isfinite(sched.alphas[0]))
        self.assertTrue(math.isfinite(sched.betas[0]))

        probs = sched.get_selection_probabilities()
        self.assertEqual(probs, [0.5, 0.5])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            sched.save_state(path)
            loaded = BanditEnsembleScheduler(_make_models((0.5, 0.5)), cfg)
            loaded.load_state(path)
            self.assertEqual(loaded.get_state(), sched.get_state())

    def test_extreme_subnormal_and_huge_priors_stay_finite(self):
        for alpha, beta in ((5e-324, 5e-324), (1e-300, 1e-300), (1e100, 1e100)):
            with self.subTest(alpha=alpha, beta=beta):
                cfg = AdaptiveEnsembleConfig(
                    strategy="discounted_thompson",
                    prior_alpha=alpha,
                    prior_beta=beta,
                    min_weight=0.0,
                    warmup_pulls_per_model=0,
                    seed=3,
                )
                sched = BanditEnsembleScheduler(_make_models((0.5, 0.5, 0.5)), cfg)
                sched.update(0, 1.0)
                probs = sched.get_selection_probabilities()
                self.assertTrue(all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs))
                self.assertAlmostEqual(sum(probs), 1.0, places=9)
                arm = sched.select_arm()
                self.assertIn(arm, (0, 1, 2))


if __name__ == "__main__":
    unittest.main()
