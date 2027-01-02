"""Tests for vectorized novelty indexing, O(k*N) diversity reference selection, and heap ranking."""

import dataclasses
import math
import random
import unittest
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np

from openevolve.config import DatabaseConfig
from openevolve.database import (
    Program,
    ProgramDatabase,
    _cosine_similarity_vectors,
    _IslandEmbeddingIndex,
    _IslandNoveltyIndex,
    evaluate_novelty,
    llm_judge_novelty,
)


def _reference_evaluate_novelty(
    program: Program,
    programs: dict,
    island_ids,
    embedding_client,
    similarity_threshold: float,
    novelty_llm,
):
    """Original O(N) scalar reference implementation of evaluate_novelty."""
    if embedding_client is None or similarity_threshold <= 0.0:
        return True, None

    embd = embedding_client.get_embedding(program.code)
    max_smlty = float("-inf")
    max_smlty_pid = None

    for pid in island_ids:
        other = programs.get(pid)
        if other is None or other.embedding is None:
            continue
        sim = _cosine_similarity_vectors(embd, other.embedding)
        if sim >= max(max_smlty, similarity_threshold):
            max_smlty = sim
            max_smlty_pid = pid

    if max_smlty_pid is None:
        return True, embd
    return llm_judge_novelty(program, programs[max_smlty_pid], novelty_llm), embd


def _reference_update_diversity_ref_set(db: ProgramDatabase) -> List[str]:
    """Original O(k^2 * N) reference implementation of _update_diversity_reference_set."""
    all_programs = list(db.programs.values())
    if len(all_programs) <= db.diversity_reference_size:
        return [p.code for p in all_programs]
    selected = []
    remaining = all_programs.copy()
    first_idx = random.randint(0, len(remaining) - 1)
    selected.append(remaining.pop(first_idx))
    while len(selected) < db.diversity_reference_size and remaining:
        max_div = -1
        best_idx = -1
        for i, cand in enumerate(remaining):
            min_div = float("inf")
            for sel in selected:
                div = db._fast_code_diversity(cand.code, sel.code)
                min_div = min(min_div, div)
            if min_div > max_div:
                max_div = min_div
                best_idx = i
        if best_idx >= 0:
            selected.append(remaining.pop(best_idx))
    return [p.code for p in selected]


class _DummyEmbeddingClient:
    def __init__(self, vec: List[float]):
        self._vec = vec

    def get_embedding(self, _code: str) -> List[float]:
        return list(self._vec)


class _DummyNoveltyLLM:
    def __init__(self, verdict: bool = False):
        self.verdict = verdict
        self.calls: int = 0
        self.last_other_code: str = ""

    async def generate_with_context(self, system_message: str, messages: List[dict]) -> str:
        self.calls += 1
        self.last_other_code = messages[0]["content"]
        return "NOVEL" if self.verdict else "NOT_NOVEL"


class TestIslandNoveltyIndex(unittest.TestCase):
    def test_indexed_vs_reference_equivalence_and_edge_cases(self):
        rng = np.random.default_rng(42)
        dim = 64
        n_progs = 300

        programs = {}
        island_ids = set()
        island_idx = _IslandNoveltyIndex()

        # Populate normal, zero-norm, empty, and mismatched-dim embeddings
        for i in range(n_progs):
            pid = f"p{i}"
            if i == 0:
                emb = [0.0] * dim  # zero norm
            elif i == 1:
                emb = []  # empty embedding
            elif i == 2:
                emb = rng.standard_normal(dim // 2).tolist()  # mismatched dim
            else:
                emb = rng.standard_normal(dim).tolist()
            programs[pid] = Program(id=pid, code=f"def f_{pid}(): return {i}", embedding=emb)
            island_ids.add(pid)
            island_idx.upsert(pid, emb)

        threshold = 0.25
        # Include random novel, zero-norm, exact match, and near-match queries
        queries = [
            rng.standard_normal(dim).tolist(),
            [0.0] * dim,
            list(programs["p5"].embedding),
            [
                0.999 * a + 0.001 * b
                for a, b in zip(programs["p10"].embedding, rng.standard_normal(dim))
            ],
        ]

        for q_idx, q in enumerate(queries):
            cand = Program(id=f"q{q_idx}", code=f"def q_{q_idx}(): pass")
            client = _DummyEmbeddingClient(q)
            llm_ref = _DummyNoveltyLLM(verdict=False)
            llm_stateless = _DummyNoveltyLLM(verdict=False)
            llm_indexed = _DummyNoveltyLLM(verdict=False)

            emb_idx = _IslandEmbeddingIndex(dim)
            for pid in island_ids:
                emb_idx.upsert(pid, programs[pid].embedding)

            ref_novel, ref_emb = _reference_evaluate_novelty(
                cand, programs, island_ids, client, threshold, llm_ref
            )
            stateless_novel, stateless_emb = evaluate_novelty(
                cand, programs, island_ids, client, threshold, llm_stateless, island_index=None
            )
            indexed_novel, indexed_emb = evaluate_novelty(
                cand,
                programs,
                island_ids,
                client,
                threshold,
                llm_indexed,
                island_index=island_idx,
            )
            hit_pid, hit_sim = emb_idx.find_most_similar(q, threshold)

            self.assertEqual(stateless_novel, ref_novel)
            self.assertEqual(indexed_novel, ref_novel)
            self.assertEqual(stateless_emb, ref_emb)
            self.assertEqual(indexed_emb, ref_emb)
            self.assertEqual(llm_stateless.calls, llm_ref.calls)
            self.assertEqual(llm_indexed.calls, llm_ref.calls)
            if ref_novel:
                self.assertIsNone(hit_pid)
            else:
                self.assertIsNotNone(hit_pid)
                self.assertGreaterEqual(hit_sim, threshold)

    def test_multi_chunk_tiled_sgemv_cross_boundary(self):
        """Force multiple L2-sized SGEMV chunks and place the only match in the last chunk."""
        rng = np.random.default_rng(123)
        dim = 1024  # chunk_rows = 256
        n_progs = 700  # 3 chunks: [0..256), [256..512), [512..700)
        emb_idx = _IslandEmbeddingIndex(dim)
        island_idx = _IslandNoveltyIndex()
        progs = {}
        island_ids = set()
        for i in range(n_progs):
            pid = f"c{i}"
            emb = rng.standard_normal(dim).tolist()
            progs[pid] = Program(id=pid, code=f"x_{pid} = {i}", embedding=emb)
            island_ids.add(pid)
            emb_idx.upsert(pid, emb)
            island_idx.upsert(pid, emb)

        # Remove one to exercise swap-with-last
        emb_idx.remove("c5")
        island_idx.remove("c5")
        island_ids.discard("c5")

        # Target the very last row after swap-with-last
        target_pid = "c699"
        target_emb = progs[target_pid].embedding
        cand = Program(id="q", code="def q(): return 1")
        client = _DummyEmbeddingClient(target_emb)
        llm_stateless = _DummyNoveltyLLM(verdict=False)
        llm_indexed = _DummyNoveltyLLM(verdict=False)

        is_novel_s, _ = evaluate_novelty(
            cand, progs, island_ids, client, 0.9, llm_stateless, island_index=None
        )
        is_novel_i, _ = evaluate_novelty(
            cand, progs, island_ids, client, 0.9, llm_indexed, island_index=island_idx
        )
        self.assertFalse(is_novel_s)
        self.assertFalse(is_novel_i)
        self.assertIn(progs[target_pid].code, llm_stateless.last_other_code)
        self.assertIn(progs[target_pid].code, llm_indexed.last_other_code)

        hit_pid, hit_sim = emb_idx.find_most_similar(target_emb, 0.9)
        self.assertEqual(hit_pid, target_pid)
        self.assertAlmostEqual(hit_sim, 1.0, places=5)

    def test_database_novelty_index_lifecycle_add_replace_reject_load(self):
        rng = np.random.default_rng(7)
        dim = 32
        base_vec = rng.standard_normal(dim).tolist()
        similar_vec = [v + 1e-4 for v in base_vec]
        novel_vec = rng.standard_normal(dim).tolist()

        fake_client = MagicMock()
        fake_client.get_embedding.side_effect = [base_vec, similar_vec, novel_vec]
        fake_llm = MagicMock()

        async def _fake_gen(*_args, **_kwargs):
            return "NOT_NOVEL"

        fake_llm.generate_with_context.side_effect = _fake_gen

        with patch("openevolve.embedding.EmbeddingClient", return_value=fake_client):
            cfg = DatabaseConfig(
                population_size=50,
                num_islands=2,
                embedding_model="test-model",
                similarity_threshold=0.95,
                novelty_llm=fake_llm,
                feature_dimensions=["complexity"],
            )
            db = ProgramDatabase(cfg)

            p1 = Program(id="p1", code="def f(x):\n    return x + 1\n", metrics={"score": 1.0})
            p2 = Program(
                id="p2", code="def f(x):\n    return x + 1 # dup\n", metrics={"score": 2.0}
            )
            p3 = Program(
                id="p3",
                code="def completely_different(a, b, c, d, e):\n    return a * b + c - d * e\n",
                metrics={"score": 3.0},
            )

            db.add(p1, target_island=0)
            db.add(p2, target_island=0)  # rejected by novelty LLM
            db.add(p3, target_island=0)  # accepted as novel

            self.assertIn("p1", db.islands[0])
            self.assertNotIn("p2", db.islands[0])
            self.assertNotIn("p2", db.programs)
            self.assertIn("p3", db.islands[0])

            # Index must stay strictly in sync with island membership (no rejected p2)
            idx0 = db._island_novelty_indices[0]
            self.assertEqual(idx0._known_ids, db.islands[0])

            # Direct mutation of island set is caught by sync()
            db.islands[0].discard("p1")
            p4 = Program(
                id="p4",
                code="def another_unrelated_fn(z):\n    return z ** 3 + 42\n",
                metrics={"score": 4.0},
            )
            fake_client.get_embedding.side_effect = [base_vec]
            fake_llm.generate_with_context.reset_mock()
            db.add(p4, target_island=0)
            # p1 was discarded from island 0, so base_vec must be judged novel without LLM call
            self.assertIn("p4", db.islands[0])
            fake_llm.generate_with_context.assert_not_called()


class TestDiversityReferenceSetEquivalence(unittest.TestCase):
    def test_exact_match_ascii_and_unicode_and_duplicates(self):
        rng = random.Random(2027)
        tokens_ascii = [
            "alpha",
            "beta",
            "gamma",
            "delta",
            "epsilon",
            "Z",
            "Q",
            "X",
            "0",
            "9",
            "_",
            "#",
            "@",
        ]
        tokens_unicode = ["α", "β", "λ", "Ω", "∑", "∫", "🚀"]

        for mode in ("ascii", "mixed_unicode"):
            cfg = DatabaseConfig(population_size=500, diversity_reference_size=20)
            db = ProgramDatabase(cfg)
            for i in range(120):
                if mode == "mixed_unicode" and i % 7 == 0:
                    body = "".join(rng.choices(tokens_unicode, k=rng.randint(1, 5)))
                else:
                    body = " ".join(rng.choices(tokens_ascii, k=rng.randint(2, 10)))
                code = f"def fn_{i % 5}():\n    return {body!r}\n"
                if i in (10, 11, 12):
                    code = "def dup():\n    return 'same'\n"
                db.programs[f"p{i}"] = Program(id=f"p{i}", code=code, metrics={"score": float(i)})

            random.seed(999)
            expected = _reference_update_diversity_ref_set(db)

            random.seed(999)
            db._update_diversity_reference_set()
            self.assertEqual(db.diversity_reference_set, expected)


class TestHeapRankingAndSerialization(unittest.TestCase):
    def test_get_best_and_top_programs_equivalence_and_edge_cases(self):
        cfg = DatabaseConfig(population_size=200, archive_size=50, num_islands=2)
        db = ProgramDatabase(cfg)
        scores = [
            -10.0,
            -2.5,
            0.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            5.0,
            5.0,
            12.3,
            -0.1,
        ]
        for i, sc in enumerate(scores):
            metrics = {"combined_score": sc, "latency": float(100 - i)}
            if i == 2:
                metrics["error"] = "timeout"  # failed eval with score 0.0 must rank below -10.0
            db.add(
                Program(id=f"p{i}", code=f"x={i}" * (i + 1), metrics=metrics),
                target_island=i % 2,
            )

        # Check default fitness ranking across all n
        all_sorted = sorted(
            db.programs.values(),
            key=db._program_rank_key,
            reverse=True,
        )
        self.assertEqual(db.get_best_program().id, all_sorted[0].id)
        self.assertEqual(db.get_top_programs(0), [])
        self.assertEqual(db.get_top_programs(-3), [])
        for n in (1, 3, 5, 20):
            got = [p.id for p in db.get_top_programs(n=n)]
            exp = [p.id for p in all_sorted[:n]]
            self.assertEqual(got, exp)

        # Check explicit combined_score with failed/NaN/negative values
        self.assertEqual(db.get_best_program(metric="combined_score").id, all_sorted[0].id)
        self.assertEqual(
            [p.id for p in db.get_top_programs(n=4, metric="combined_score")],
            [p.id for p in all_sorted[:4]],
        )

        # Check non-combined metric
        lat_sorted = sorted(
            [p for p in db.programs.values() if "latency" in p.metrics],
            key=lambda p: p.metrics["latency"],
            reverse=True,
        )
        self.assertEqual(db.get_best_program(metric="latency").id, lat_sorted[0].id)
        self.assertEqual(
            [p.id for p in db.get_top_programs(n=3, metric="latency")],
            [p.id for p in lat_sorted[:3]],
        )

    def test_enforce_population_limit_preserves_elites_and_evicts_worst(self):
        cfg = DatabaseConfig(population_size=10, archive_size=5, num_islands=2)
        db = ProgramDatabase(cfg)
        for i in range(25):
            db.add(
                Program(
                    id=f"p{i}",
                    code=f"def f():\n    return {i}\n",
                    metrics={"combined_score": float(i - 5)},
                ),
                target_island=i % 2,
            )
        self.assertLessEqual(len(db.programs), 11)  # population_size + optional orphan_best
        self.assertIsNotNone(db.get_best_program())
        self.assertEqual(db.get_best_program().metrics["combined_score"], 19.0)

    def test_program_from_dict_subclass_preserves_extra_fields(self):
        @dataclasses.dataclass
        class SubProgram(Program):
            extra_tag: str = "default"

        inst = SubProgram.from_dict(
            {"id": "s1", "code": "pass", "extra_tag": "ok", "unknown_key": 123}
        )
        self.assertIsInstance(inst, SubProgram)
        self.assertEqual(inst.extra_tag, "ok")
        self.assertFalse(math.isnan(inst.timestamp))


if __name__ == "__main__":
    unittest.main()
