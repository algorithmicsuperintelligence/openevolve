"""Correctness and edge-case tests for line-boundary diff matching and Myers edit distance."""

import random
import unittest
from typing import List, Tuple

from openevolve.utils.code_utils import (
    _can_apply_linewise,
    _find_search_lines,
    _LineHaystack,
    apply_diff,
    apply_diff_blocks,
    calculate_edit_distance,
    split_diffs_by_target,
)


def _dp_edit_distance(code1: str, code2: str) -> int:
    """Reference O(m * n) two-row dynamic programming Levenshtein distance."""
    if code1 == code2:
        return 0
    if len(code1) < len(code2):
        code1, code2 = code2, code1
    m, n = len(code1), len(code2)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        ch1 = code1[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ch1 == code2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def _ref_find_search_lines(lines: List[str], search_lines: List[str]) -> int:
    if not any(line.strip() for line in search_lines):
        return -1 if any(line.strip() for line in lines) else 0
    size = len(search_lines)
    for i in range(len(lines) - size + 1):
        if lines[i : i + size] == search_lines:
            return i
    stripped_search = [line.rstrip() for line in search_lines]
    for i in range(len(lines) - size + 1):
        if [line.rstrip() for line in lines[i : i + size]] == stripped_search:
            return i
    return -1


class TestLineBoundaryDiffMatching(unittest.TestCase):
    def test_whole_line_boundary_rejects_midline_substring(self) -> None:
        lines = ["foobar", "baz", "qux"]
        self.assertEqual(_find_search_lines(lines, ["bar", "baz"]), -1)
        self.assertEqual(_find_search_lines(lines, ["foo", "baz"]), -1)
        self.assertEqual(_find_search_lines(lines, ["foobar", "ba"]), -1)
        self.assertEqual(_find_search_lines(lines, ["foobar", "baz"]), 0)
        self.assertEqual(_find_search_lines(lines, ["baz", "qux"]), 1)

    def test_trailing_whitespace_fuzzy_match_and_exact_priority(self) -> None:
        lines = ["alpha   ", "beta", "gamma\t ", "alpha", "beta"]
        # Exact match at index 3 wins over fuzzy match at index 0
        self.assertEqual(_find_search_lines(lines, ["alpha", "beta"]), 3)
        # Trailing-whitespace-only variant matches earliest occurrence at index 0
        self.assertEqual(_find_search_lines(lines, ["alpha  ", "beta   "]), 0)
        # Longer than haystack returns -1
        self.assertEqual(_find_search_lines(["a"], ["a", "b"]), -1)

    def test_blank_lines_inside_non_blank_pattern(self) -> None:
        lines = ["def f():", "", "    return 1", "", "def g():", "    pass"]
        self.assertEqual(_find_search_lines(lines, ["def f():", "", "    return 1"]), 0)
        self.assertEqual(_find_search_lines(lines, ["", "def g():"]), 3)
        self.assertEqual(_find_search_lines(lines, ["", "    return 1", ""]), 1)

    def test_apply_diff_blocks_multi_block_reuses_index_accurately(self) -> None:
        src = "line0  \nline1\nline2\nline3\nline4"
        blocks: List[Tuple[str, str]] = [
            ("missing_a\nmissing_b", "ignored"),
            ("line1  ", "LINE1"),
            ("line2\nline3", "MID_A\nMID_B\nMID_C"),
            ("LINE1", "FINAL1"),
            ("line4", "LINE4"),
        ]
        out, applied = apply_diff_blocks(src, blocks)
        self.assertEqual(applied, 4)
        self.assertEqual(out, "line0  \nFINAL1\nMID_A\nMID_B\nMID_C\nLINE4")

    def test_apply_diff_preserves_crlf_and_handles_empty(self) -> None:
        self.assertEqual(apply_diff("", "<<<<<<< SEARCH\n=======\nx = 1\n>>>>>>> REPLACE"), "x = 1")
        crlf_src = "a = 1\r\nb = 2\r\nc = 3"
        diff = "<<<<<<< SEARCH\nb = 2   \n=======\nb = 20\n>>>>>>> REPLACE"
        self.assertEqual(apply_diff(crlf_src, diff), "a = 1\r\nb = 20\r\nc = 3")

    def test_split_diffs_by_target_equivalence_and_ambiguity(self) -> None:
        code = "def f():\n    a = 1   \n    b = 2\n    return a + b"
        desc = "Summary line\nOptimize inner loop   \nEnd"
        blocks = [
            ("    a = 1", "    a = 10"),
            ("Optimize inner loop", "Vectorize inner loop"),
            ("nonexistent_a\nnonexistent_b", "whatever"),
            ("    b = 2", "    b = 20"),
        ]
        code_b, desc_b, unmatched = split_diffs_by_target(
            blocks, code_text=code, changes_description_text=desc
        )
        self.assertEqual(code_b, [blocks[0], blocks[3]])
        self.assertEqual(desc_b, [blocks[1]])
        self.assertEqual(unmatched, [blocks[2]])

        with self.assertRaises(ValueError):
            split_diffs_by_target(
                [("shared", "new")],
                code_text="shared\nother",
                changes_description_text="shared  \nother",
            )

    def test_line_haystack_matches_reference_on_random_inputs(self) -> None:
        rng = random.Random(77)
        vocab = ["x = 1", "y = 2", "z = 3", "return x", "x = 1  ", "y = 2\t", "  # comment"]
        for _ in range(100):
            lines = [rng.choice(vocab) for _ in range(rng.randint(1, 40))]
            start = rng.randint(0, len(lines) - 1)
            length = rng.randint(1, min(6, len(lines) - start))
            needle = [
                lines[start + k] + ("  " if rng.random() < 0.3 else "") for k in range(length)
            ]
            hay = _LineHaystack(lines)
            expected = _ref_find_search_lines(lines, needle)
            self.assertEqual(hay.find(needle), expected)
            self.assertEqual(_find_search_lines(lines, needle), expected)
            self.assertEqual(_can_apply_linewise(lines, needle), expected >= 0)
            self.assertFalse(_can_apply_linewise(lines, []))


class TestMyersEditDistance(unittest.TestCase):
    def test_edge_cases(self) -> None:
        cases = [
            ("", ""),
            ("", "abc"),
            ("abc", ""),
            ("a", "a"),
            ("a", "b"),
            ("abc", "b"),
            ("abc", "z"),
            ("aaaa", "aaaa"),
            ("aaaa", "bbbb"),
            ("ab" * 30, "ba" * 30),
            ("prefix_" + "mid" * 20 + "_suffix", "prefix_" + "MOD" * 20 + "_suffix"),
            ("héllo wörld 🚀", "héllo world 🚀"),
        ]
        for s1, s2 in cases:
            self.assertEqual(
                calculate_edit_distance(s1, s2),
                _dp_edit_distance(s1, s2),
                f"Failed for ({s1!r}, {s2!r})",
            )

    def test_randomized_fuzz_matches_dp(self) -> None:
        rng = random.Random(2027)
        alphabets = ["ab", "abcd\n ()", "abcdef0123456789\n    =+-*/()[]{}:,"]
        for _ in range(250):
            alpha = rng.choice(alphabets)
            s1 = "".join(rng.choices(alpha, k=rng.randint(0, 90)))
            s2 = "".join(rng.choices(alpha, k=rng.randint(0, 90)))
            self.assertEqual(calculate_edit_distance(s1, s2), _dp_edit_distance(s1, s2))
            # Symmetry
            self.assertEqual(calculate_edit_distance(s1, s2), calculate_edit_distance(s2, s1))


if __name__ == "__main__":
    unittest.main()
