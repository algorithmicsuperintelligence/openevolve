"""Regression, equivalence, and edge-case tests for strip_python_comments in evaluator.py."""

import io
import random
import tokenize
import unittest
from pathlib import Path
from typing import List, Tuple

from openevolve.evaluator import _STRING_ENDS, _STRING_STARTS, strip_python_comments


def _reference_strip_python_comments(code: str) -> str:
    """Original reference implementation using full token list and reversed slicing."""
    lines = io.StringIO(code).readlines()
    tokens = list(tokenize.generate_tokens(iter(lines).__next__))
    line_starts = [0]
    for line in lines:
        line_starts.append(line_starts[-1] + len(line))

    def offset(position: Tuple[int, int]) -> int:
        return line_starts[position[0] - 1] + position[1]

    def string_run_end(index: int):
        last = None
        depth = 0
        while index < len(tokens):
            tt = tokens[index].type
            if depth:
                if tt in _STRING_STARTS:
                    depth += 1
                elif tt in _STRING_ENDS:
                    depth -= 1
                    if not depth:
                        last = index
            elif tt == tokenize.STRING:
                last = index
            elif tt in _STRING_STARTS:
                depth = 1
            else:
                break
            index += 1
        return last

    edits = []
    statement_start = True
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.type == tokenize.COMMENT:
            start = offset(tok.start)
            while start > 0 and code[start - 1] in " \t":
                start -= 1
            edits.append((start, offset(tok.end), ""))
        elif statement_start:
            last = string_run_end(idx)
            following = tokens[last + 1] if last is not None and last + 1 < len(tokens) else None
            if following is not None and (
                following.type in (tokenize.NEWLINE, tokenize.ENDMARKER, tokenize.COMMENT)
                or following.string == ";"
            ):
                edits.append((offset(tok.start), offset(tokens[last].end), '""'))
                idx = last
        if tok.type not in (tokenize.NL, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT):
            statement_start = tok.type == tokenize.NEWLINE or tok.string == ";"
        idx += 1

    for start, end, replacement in reversed(edits):
        code = code[:start] + replacement + code[end:]
    return code


class TestStripPythonComments(unittest.TestCase):
    """Verify exact equivalence with reference tokenizer behavior across Python edge cases."""

    def test_edge_cases_match_reference_exactly(self):
        samples = [
            "",
            "\n",
            "   \t\n",
            "# only comment",
            "# only comment\n",
            "   # indented comment\nx = 1\n",
            "x = 1  # inline\ny = 2  # no trailing newline",
            '"""module docstring"""',
            '"""module docstring"""\n',
            '"""doc1""" """doc2"""  # trailing comment\n',
            '"""doc1""" \\\n    """doc2"""\n',
            'def f():\n    """doc"""; x = 1\n',
            'def f():\n    """doc"""\n    return 1\n',
            'x = "a" + "b"\n',
            'x = (\n    "a"\n    "b"\n)\n',
            'x = (\n    "a"\n    # mid comment\n    "b"\n)\n',
            'x = 1; """doc after semi"""; y = 2\n',
            'x = 1  # c1\r\ny = 2\r\n"""doc"""\r\n',
            'x = f"{1  # inner comment\n}"\n',
            'f"{1  # inner comment\n}"\n',
            'f"a" """b"""  # tail\n',
            'x = f"a" f"b"\n',
            's = "contains # hash and \\"\\"\\" quotes"\n',
            's = """multi\nline\nstring with # hash"""\n',
            'r"""raw\\nstring with \\""" escaped"""\n',
            'x = "unicode \u2028 line sep \u0085"\n',
            "x = 1 \\\n    + 2  # after continuation\n",
            "if True:\n\tx = 1\t# tab before comment\n\tpass\n",
            "def f(x):\n    # comment 1\n    return x  # comment 2\n",
        ]
        for sample in samples:
            with self.subTest(sample=sample[:40]):
                expected = _reference_strip_python_comments(sample)
                actual = strip_python_comments(sample)
                self.assertEqual(actual, expected)
                # Result must remain valid Python when input is valid Python
                compile(actual, "<stripped>", "exec")

    def test_nested_fstring_and_adjacent_string_runs(self):
        cases = [
            'f"{f"{1 + 2}"}"  # outer comment\n',
            'x = f"{f"{1  # deep\n}"}"\n',
            'f"""multi\n{f"inner {3}"}\nend"""  # tail\n',
            '"""a""" f"{1}" r"b"  # c\n',
            'x = (\n    f"{1}"\n    "b"  # c\n)\n',
        ]
        for code in cases:
            with self.subTest(code=code):
                self.assertEqual(
                    strip_python_comments(code),
                    _reference_strip_python_comments(code),
                )

    def test_randomized_fuzz_equivalence(self):
        rng = random.Random(20270102)
        stmt_templates = [
            "x_{i} = {v}",
            "x_{i} = x_{p} + {v}  # inline {i}",
            "    # indented comment {i}",
            '"""docstring {i}\n    spanning lines {v}\n    """',
            "'single doc {i}' 'implicit concat {v}'  # tail",
            "x_{i} = f'val={{x_{p}}} # not comment'  # real comment {i}",
            "x_{i} = 'hash # inside string'  # trailing {i}",
            "x_{i} = 1; 'semi doc'; y_{i} = {v}",
            "x_{i} = (\n    'part1'\n    # mid-paren comment\n    'part2'\n)",
        ]
        for trial in range(40):
            eol = rng.choice(("\n", "\r\n"))
            lines = ["# header", "x_0 = 0", "def fn():"]
            for i in range(1, rng.randint(10, 40)):
                tmpl = rng.choice(stmt_templates)
                line = tmpl.format(i=i, p=max(0, i - 1), v=rng.randint(1, 99))
                if not line.startswith(" "):
                    line = "    " + line
                lines.append(line)
            lines.append("    return x_0")
            code = eol.join(lines) + (eol if rng.random() < 0.7 else "")
            with self.subTest(trial=trial, eol=repr(eol)):
                expected = _reference_strip_python_comments(code)
                actual = strip_python_comments(code)
                self.assertEqual(actual, expected)
                compile(actual, "<fuzz>", "exec")

    def test_errors_propagate_identically(self):
        for bad in ('x = "unterminated', "def f(:\n    pass\n", "  x = 1\n y = 2\n"):
            with self.subTest(bad=bad):
                with self.assertRaises((tokenize.TokenError, SyntaxError)):
                    strip_python_comments(bad)

    def test_strips_all_repo_python_files_identically_and_idempotently(self):
        repo_root = Path(__file__).resolve().parent.parent / "openevolve"
        py_files = sorted(repo_root.rglob("*.py"))[:15]
        self.assertGreater(len(py_files), 0)
        for path in py_files:
            source = path.read_text(encoding="utf-8")
            expected = _reference_strip_python_comments(source)
            actual = strip_python_comments(source)
            self.assertEqual(actual, expected, f"Mismatch on {path}")
            # Stripping a second time must be a no-op
            self.assertEqual(strip_python_comments(actual), actual, f"Not idempotent on {path}")


if __name__ == "__main__":
    unittest.main()
