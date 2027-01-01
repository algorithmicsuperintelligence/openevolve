"""
Tests for code utilities in openevolve.utils.code_utils
"""

import unittest

from openevolve.utils.code_utils import (
    _format_block_lines,
    apply_diff,
    apply_diff_blocks,
    enforce_evolve_blocks,
    extract_code_language,
    extract_diffs,
    format_diff_summary,
    parse_evolve_blocks,
    parse_full_rewrite,
)


class TestCodeUtils(unittest.TestCase):
    """Tests for code utilities"""

    def test_extract_code_language_java(self):
        sources = [
            "package demo;\nimport java.util.List;\npublic class Demo {}",
            "import java.util.List;\npublic class Demo {}",
            "import static java.util.Collections.emptyList;\npublic class Demo {}",
            "public class Demo {}",
        ]
        for source in sources:
            with self.subTest(source=source):
                self.assertEqual(extract_code_language(source), "java")

    def test_extract_code_language_python(self):
        sources = [
            "import os\nprint(os.getcwd())",
            "from math import sqrt\nprint(sqrt(4))",
            "def solve():\n    return 1",
            "class Demo:\n    pass",
            "import java",
            "import java.util",
            "import java_api",
            "from java import util",
            'import os\npackage = "demo"',
            "class Demo(Base):\n    pass",
            "from typing import List\nclass Demo:\n    items: List[int] = []",
        ]
        for source in sources:
            with self.subTest(source=source):
                self.assertEqual(extract_code_language(source), "python")

    def test_extract_code_language_javascript_modules_and_classes(self):
        sources = [
            'import { readFileSync } from "node:fs";\nfunction solve() { return 1; }',
            "import fs from 'fs';\nconst data = fs.readFileSync('input.txt');",
            "import * as path from 'path';\nconst p = path.join('a', 'b');",
            "import './polyfill.js';\nconst x = 1;",
            "export function solve(n) {\n  return n;\n}",
            "class Solver {\n  run() { return 1; }\n}",
            "class Fast extends Solver {\n  run() { return 2; }\n}",
        ]
        for source in sources:
            with self.subTest(source=source):
                self.assertEqual(extract_code_language(source), "javascript")

    def test_extract_code_language_other_signatures(self):
        sources = [
            ("#include <iostream>\nint main() { return 0; }", "cpp"),
            ("function solve() { return 1; }", "javascript"),
            ("fn main() {}", "rust"),
            ("SELECT * FROM users;", "sql"),
            ("42 + 7", "unknown"),
        ]
        for source, language in sources:
            with self.subTest(language=language):
                self.assertEqual(extract_code_language(source), language)

    def test_extract_code_language_cpp_classes(self):
        sources = [
            "#include <vector>\nclass Fast : public Solver {\npublic:\n    int run() { return 1; }\n};",
            "#include <iostream>\nclass Solver\n{\npublic:\n    int run();\n};",
            '#include "solver.hpp"\nclass Solver final {\npublic:\n    int run() { return 1; }\n};',
            "#include <memory>\nclass Helper;\nint main() { return 0; }",
            "class Fast : public Solver {\npublic:\n    int run() { return 1; }\n};",
            "template <typename T>\nclass Box {\npublic:\n    T value;\n};",
        ]
        for source in sources:
            with self.subTest(source=source):
                self.assertEqual(extract_code_language(source), "cpp")

        self.assertEqual(
            extract_code_language("# include notes\ndef solve():\n    return 1"),
            "python",
        )

    def test_extract_code_language_rust_items(self):
        sources = [
            "use std::cmp::Ordering;\nconst LIMIT: usize = 16;\nfn main() {}",
            "static LIMIT: u32 = 10;\nlet mut x = 1;",
            "use std::collections::HashMap;\n\npub fn solve(xs: &[i64]) -> i64 {\n    0\n}",
            "pub(crate) fn helper() {}",
            "pub struct Solver {\n    n: usize,\n}",
            "impl Solver {}",
        ]
        for source in sources:
            with self.subTest(source=source):
                self.assertEqual(extract_code_language(source), "rust")

    def test_extract_code_language_go(self):
        sources = [
            'package main\n\nimport (\n\t"fmt"\n)\n\nfunc main() {\n\tfmt.Println(1)\n}\n',
            'package main\r\n\r\nimport "fmt"\r\n\r\nfunc main() {}\r\n',
            "package main\n\nfunc main() {}\n",
            "// Package solver packs circles.\npackage solver // v2\n\nconst n = 3\n\n"
            "func (s *Solver) Run() int { return n }\n",
        ]
        for source in sources:
            with self.subTest(source=source):
                self.assertEqual(extract_code_language(source), "go")

        self.assertNotEqual(extract_code_language("package demo\n\nfun main() {}\n"), "go")

    def test_parse_full_rewrite_line_endings(self):
        for newline in ("\n", "\r\n"):
            with self.subTest(newline=repr(newline)):
                code = f"def solve():{newline}    return 42"
                response = f"Updated program:{newline}```python{newline}{code}{newline}```"
                result = parse_full_rewrite(response)
                self.assertEqual(result, code)
                namespace = {}
                exec(result, namespace)
                self.assertEqual(namespace["solve"](), 42)

    def test_parse_full_rewrite_literal_language(self):
        response = "```c\nint wrong;\n```\n```c++\nint correct;\n```"
        self.assertEqual(parse_full_rewrite(response, "c++"), "int correct;")

    def test_parse_full_rewrite_horizontal_whitespace_after_language(self):
        for whitespace in (" ", "\t", " \t"):
            for newline in ("\n", "\r\n"):
                with self.subTest(whitespace=repr(whitespace), newline=repr(newline)):
                    response = (
                        f"```python{whitespace}{newline}"
                        f"def run():{newline}    return 42{newline}```"
                    )
                    namespace = {}
                    exec(parse_full_rewrite(response), namespace)
                    self.assertEqual(namespace["run"](), 42)

    def test_parse_full_rewrite_fallbacks(self):
        for response in ("```\nx = 1\n```", "x = 1"):
            with self.subTest(response=response):
                self.assertEqual(parse_full_rewrite(response), "x = 1")

    def test_parse_full_rewrite_other_language_tag(self):
        for tag in ("py", "python3", "Python", "c++"):
            for newline in ("\n", "\r\n"):
                with self.subTest(tag=tag, newline=repr(newline)):
                    response = f"```{tag}{newline}x = 1{newline}```"
                    self.assertEqual(parse_full_rewrite(response), "x = 1")
        response = "```js\nconsole.log(1)\n```"
        self.assertEqual(parse_full_rewrite(response, "javascript"), "console.log(1)")

    def test_extract_diffs(self):
        """Test extracting diffs from a response"""
        diff_text = """
        Let's improve this code:

        <<<<<<< SEARCH
        def hello():
            print("Hello")
        =======
        def hello():
            print("Hello, World!")
        >>>>>>> REPLACE

        Another change:

        <<<<<<< SEARCH
        x = 1
        =======
        x = 2
        >>>>>>> REPLACE
        """

        diffs = extract_diffs(diff_text)
        self.assertEqual(len(diffs), 2)
        self.assertEqual(
            diffs[0][0],
            """        def hello():
            print(\"Hello\")""",
        )
        self.assertEqual(
            diffs[0][1],
            """        def hello():
            print(\"Hello, World!\")""",
        )
        self.assertEqual(diffs[1][0], "        x = 1")
        self.assertEqual(diffs[1][1], "        x = 2")

    def test_apply_diff(self):
        """Test applying diffs to code"""
        original_code = """
        def hello():
            print("Hello")

        x = 1
        y = 2
        """

        diff_text = """
        <<<<<<< SEARCH
        def hello():
            print("Hello")
        =======
        def hello():
            print("Hello, World!")
        >>>>>>> REPLACE

        <<<<<<< SEARCH
        x = 1
        =======
        x = 2
        >>>>>>> REPLACE
        """

        expected_code = """
        def hello():
            print("Hello, World!")

        x = 2
        y = 2
        """

        result = apply_diff(original_code, diff_text)

        # Normalize whitespace for comparison
        self.assertEqual(
            result,
            expected_code,
        )


class TestDiffDelimiterValidation(unittest.TestCase):
    """Tests for rejecting malformed SEARCH/REPLACE delimiter sequences"""

    VALID_BLOCK = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n"

    def test_valid_blocks_with_prose(self):
        text = "Plan:\n" + self.VALID_BLOCK + "and\n" + self.VALID_BLOCK.replace("x", "y")
        self.assertEqual(extract_diffs(text), [("x = 1", "x = 2"), ("y = 1", "y = 2")])

    def test_extra_separator_in_replace_raises(self):
        text = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n=======\nx = 3\n>>>>>>> REPLACE\n"
        with self.assertRaises(ValueError):
            extract_diffs(text)

    def test_extra_separator_does_not_reach_code(self):
        text = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n=======\n>>>>>>> REPLACE\n"
        with self.assertRaises(ValueError):
            apply_diff("x = 1", text)

    def test_nested_search_raises(self):
        text = "<<<<<<< SEARCH\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n"
        with self.assertRaises(ValueError):
            extract_diffs(text)

    def test_stray_marker_outside_block_raises(self):
        for stray in ("=======\n", ">>>>>>> REPLACE\n", "<<<<<<< SEARCH\n"):
            with self.subTest(stray=stray):
                with self.assertRaises(ValueError):
                    extract_diffs(self.VALID_BLOCK + stray)
                with self.assertRaises(ValueError):
                    extract_diffs(stray + self.VALID_BLOCK)

    def test_no_blocks_returns_empty(self):
        self.assertEqual(extract_diffs("no diff here"), [])

    def test_custom_pattern_keeps_its_own_grammar(self):
        pattern = r"<<<<<<< SEARCH\n(.*?)=======\n(.*?)>>>>>>> REPLACE\n?"
        text = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n=======\n>>>>>>> REPLACE\n"
        self.assertEqual(extract_diffs(text, pattern), [("x = 1", "x = 2\n=======")])

    def test_config_default_uses_standard_pattern(self):
        from openevolve.config import Config
        from openevolve.utils.code_utils import _STANDARD_DIFF_PATTERN

        # Validation is keyed on equality with the standard pattern, so the
        # config default must stay identical to it.
        self.assertEqual(Config().diff_pattern, _STANDARD_DIFF_PATTERN)

    def test_config_default_pattern_is_validated(self):
        from openevolve.config import Config

        text = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n=======\n>>>>>>> REPLACE\n"
        with self.assertRaises(ValueError):
            extract_diffs(text, Config().diff_pattern)

    # --- malformed shapes -------------------------------------------------

    def test_extra_separator_in_second_block_raises(self):
        bad = "<<<<<<< SEARCH\ny = 1\n=======\ny = 2\n=======\n>>>>>>> REPLACE\n"
        with self.assertRaises(ValueError):
            extract_diffs(self.VALID_BLOCK + bad)

    def test_extra_separator_in_search_raises(self):
        text = "<<<<<<< SEARCH\nx = 1\n=======\n=======\nx = 2\n>>>>>>> REPLACE\n"
        with self.assertRaises(ValueError):
            extract_diffs(text)

    def test_missing_separator_raises(self):
        text = "<<<<<<< SEARCH\nx = 1\n>>>>>>> REPLACE\n"
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            extract_diffs(text)

    def test_missing_replace_marker_raises(self):
        text = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n"
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            extract_diffs(text)

    def test_missing_search_marker_raises(self):
        text = "x = 1\n=======\nx = 2\n>>>>>>> REPLACE\n"
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            extract_diffs(text)

    def test_malformed_block_error_message(self):
        text = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n=======\n>>>>>>> REPLACE\n"
        with self.assertRaisesRegex(ValueError, "Malformed SEARCH/REPLACE delimiter sequence"):
            extract_diffs(text)

    def test_indented_extra_separator_raises(self):
        text = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n    =======\n>>>>>>> REPLACE\n"
        with self.assertRaises(ValueError):
            extract_diffs(text)

    def test_separator_with_trailing_whitespace_raises(self):
        text = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n=======  \t\n>>>>>>> REPLACE\n"
        with self.assertRaises(ValueError):
            extract_diffs(text)

    def test_crlf_response_is_parsed(self):
        text = "<<<<<<< SEARCH\r\nx = 1\r\n=======\r\nx = 2\r\n>>>>>>> REPLACE\r\n"
        self.assertEqual(extract_diffs(text), [("x = 1", "x = 2")])
        self.assertEqual(apply_diff("x = 1\ny = 1", text), "x = 2\ny = 1")

    def test_multiline_response_uses_logical_lines(self):
        search = "x = 1\ny = 2"
        replacement = "x = 3\ny = 4"
        near_match = "x = 1  \ny = 2"
        original = f"{near_match}\n\n{search}\nz = x + y\n"
        expected = f"{near_match}\n\n{replacement}\nz = x + y\n"
        diff = f"<<<<<<< SEARCH\n{search}\n=======\n{replacement}\n>>>>>>> REPLACE\n"

        for newline in ("\n", "\r\n"):
            with self.subTest(newline=repr(newline)):
                response = diff.replace("\n", newline)
                blocks = extract_diffs(response)
                self.assertEqual(blocks, [(search, replacement)])
                self.assertEqual(apply_diff(original, response), expected)
                self.assertEqual(apply_diff_blocks(original, blocks), (expected, 1))

    def test_marker_lines_with_trailing_whitespace_are_parsed(self):
        text = "<<<<<<< SEARCH  \nx = 1\n=======\t\nx = 2\n>>>>>>> REPLACE \n"
        self.assertEqual(extract_diffs(text), [("x = 1", "x = 2")])

    def test_apply_diff_leaves_no_partial_changes(self):
        # A valid first block must not be applied when a later block is malformed.
        bad = "<<<<<<< SEARCH\ny = 1\n=======\ny = 2\n=======\n>>>>>>> REPLACE\n"
        original = "x = 1\ny = 1"
        with self.assertRaises(ValueError):
            apply_diff(original, self.VALID_BLOCK + bad)

    # --- look-alikes that are not delimiter lines ---------------------------

    def test_longer_equals_run_is_not_a_marker(self):
        text = "<<<<<<< SEARCH\nx = 1\n=======\n========\nx = 2\n>>>>>>> REPLACE\n"
        self.assertEqual(extract_diffs(text), [("x = 1", "========\nx = 2")])

    def test_shorter_equals_run_is_not_a_marker(self):
        text = "<<<<<<< SEARCH\nx = 1\n=======\n======\nx = 2\n>>>>>>> REPLACE\n"
        self.assertEqual(extract_diffs(text), [("x = 1", "======\nx = 2")])

    def test_separator_inside_code_line_is_allowed(self):
        replace = "print('=======')\n# ======= section\nsep = '=' * 7"
        text = f"<<<<<<< SEARCH\nx = 1\n=======\n{replace}\n>>>>>>> REPLACE\n"
        self.assertEqual(extract_diffs(text), [("x = 1", replace)])

    def test_code_line_ending_in_separator_does_not_split_search(self):
        # A banner comment such as "# =====" ends with the separator text; only a
        # line that is the separator ends the SEARCH section.
        banner = "# " + "=" * 25
        search = f"{banner}\n# Helpers\n{banner}\ndef f(x):\n    return x + 1"
        replace = f"{banner}\n# Helpers\n{banner}\ndef f(x):\n    return x + 2"
        text = f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE\n"
        self.assertEqual(extract_diffs(text), [(search, replace)])
        self.assertEqual(apply_diff(search + "\n", text), replace + "\n")

    def test_code_line_ending_in_marker_text_is_not_a_marker(self):
        search = "x = 1  # <<<<<<< SEARCH"
        replace = "x = 2  # >>>>>>> REPLACE"
        text = f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE\n"
        self.assertEqual(extract_diffs(text), [(search, replace)])

    def test_marker_words_in_prose_are_allowed(self):
        text = (
            "I use the ======= separator and >>>>>>> REPLACE marker below.\n"
            + self.VALID_BLOCK
            + "Done; see <<<<<<< SEARCH above.\n"
        )
        self.assertEqual(extract_diffs(text), [("x = 1", "x = 2")])

    def test_marker_prefix_with_extra_text_is_not_a_marker(self):
        text = self.VALID_BLOCK + "<<<<<<< SEARCHING\n>>>>>>> REPLACEMENT\n"
        self.assertEqual(extract_diffs(text), [("x = 1", "x = 2")])

    # --- valid forms that must keep working -------------------------------

    def test_empty_replace_is_valid(self):
        text = "<<<<<<< SEARCH\nx = 1\n=======\n>>>>>>> REPLACE\n"
        self.assertEqual(extract_diffs(text), [("x = 1", "")])
        self.assertEqual(apply_diff("x = 1\ny = 2", text), "\ny = 2")

    def test_empty_search_is_valid(self):
        text = "<<<<<<< SEARCH\n=======\nx = 2\n>>>>>>> REPLACE\n"
        self.assertEqual(extract_diffs(text), [("", "x = 2")])

    def test_blocks_inside_code_fences_are_valid(self):
        text = "```python\n" + self.VALID_BLOCK + "```\n"
        self.assertEqual(extract_diffs(text), [("x = 1", "x = 2")])

    def test_valid_multi_block_apply(self):
        second = self.VALID_BLOCK.replace("x", "y")
        self.assertEqual(apply_diff("x = 1\ny = 1", self.VALID_BLOCK + second), "x = 2\ny = 2")

    def test_response_ending_without_newline_is_valid(self):
        text = self.VALID_BLOCK.rstrip("\n")
        self.assertEqual(extract_diffs(text), [("x = 1", "x = 2")])


class TestSearchWhitespaceTolerance(unittest.TestCase):
    """SEARCH text that differs only in trailing whitespace still matches (#346)"""

    def test_search_without_trailing_spaces_matches(self):
        original = "def f():   \n    return 1  \n"
        diff = "<<<<<<< SEARCH\ndef f():\n    return 1\n=======\ndef f():\n    return 2\n>>>>>>> REPLACE"
        self.assertEqual(apply_diff(original, diff), "def f():\n    return 2\n")

    def test_search_with_extra_trailing_spaces_matches(self):
        original = "x = 1\ny = 1"
        code, applied = apply_diff_blocks(original, [("x = 1   ", "x = 2")])
        self.assertEqual((code, applied), ("x = 2\ny = 1", 1))

    def test_exact_match_is_preferred(self):
        # The exact occurrence wins over an earlier whitespace-only match.
        original = "x = 1  \nx = 1"
        code, applied = apply_diff_blocks(original, [("x = 1", "x = 2")])
        self.assertEqual((code, applied), ("x = 1  \nx = 2", 1))

    def test_leading_whitespace_is_not_ignored(self):
        original = "    x = 1"
        code, applied = apply_diff_blocks(original, [("x = 1", "x = 2")])
        self.assertEqual((code, applied), ("    x = 1", 0))

    def test_unmatched_block_counts_zero(self):
        code, applied = apply_diff_blocks("x = 1", [("y = 1", "y = 2"), ("x = 1", "x = 3")])
        self.assertEqual((code, applied), ("x = 3", 1))

    def test_blank_search_does_not_match_a_blank_line(self):
        original = '"""Title\n\n\nDetails\n"""\nx = 1\n'
        for search in ("", "  ", "\n"):
            with self.subTest(search=search):
                result = apply_diff_blocks(original, [(search, "y = 2"), ("x = 1", "x = 3")])
                self.assertEqual(result, (original.replace("x = 1", "x = 3"), 1))
        diff = "<<<<<<< SEARCH\n=======\ny = 2\n>>>>>>> REPLACE"
        self.assertEqual(apply_diff(original, diff), original)

    def test_blank_search_fills_blank_text(self):
        self.assertEqual(apply_diff_blocks("", [("", "x = 1")]), ("x = 1", 1))
        self.assertEqual(apply_diff_blocks("\n", [("", "x = 1")]), ("x = 1\n", 1))


class TestCrLfLineEndings(unittest.TestCase):
    """CRLF sources keep CRLF output and match LF diffs"""

    @staticmethod
    def _apply(original, search, replace, eol="\n"):
        diff = f"<<<<<<< SEARCH{eol}{search}{eol}======={eol}{replace}{eol}>>>>>>> REPLACE{eol}"
        return apply_diff(original, diff)

    def test_multiline_search_matches_crlf_source(self):
        original = 'DATA = """a\r\nb\r\n"""\r\nx = 1\r\n'
        child = self._apply(original, 'b\n"""\nx = 1', 'c\n"""\nx = 2', eol="\r\n")
        self.assertEqual(child, 'DATA = """a\r\nc\r\n"""\r\nx = 2\r\n')
        self.assertNotIn("\n", child.replace("\r\n", ""))

    def test_single_line_apply_diff_keeps_crlf_consistent(self):
        original = "x = 1\r\ny = 2\r\n"
        self.assertEqual(self._apply(original, "x = 1", "x = 9"), "x = 9\r\ny = 2\r\n")

    def test_lf_source_unchanged_with_crlf_diff(self):
        original = "x = 1\ny = 2\n"
        self.assertEqual(self._apply(original, "x = 1", "x = 9", eol="\r\n"), "x = 9\ny = 2\n")

    def test_parse_evolve_blocks_crlf_has_no_carriage_return(self):
        code = "# EVOLVE-BLOCK-START\r\nx = 1\r\n# EVOLVE-BLOCK-END\r\n"
        self.assertEqual(parse_evolve_blocks(code), [(0, 2, "x = 1")])

    def test_enforce_evolve_blocks_parent_end_eol(self):
        child = "a = 99\n# EVOLVE-BLOCK-START\nx = 2\n# EVOLVE-BLOCK-END\nb = 99\n"
        for end_eol in ("\r\n", "\n"):
            with self.subTest(end_eol=end_eol):
                parent = (
                    f"a = 0\r\n# EVOLVE-BLOCK-START\r\nx = 1\r\n# EVOLVE-BLOCK-END{end_eol}b = 0\n"
                )
                expected = (
                    f"a = 0\r\n# EVOLVE-BLOCK-START\r\nx = 2\r\n# EVOLVE-BLOCK-END{end_eol}b = 0\n"
                )
                self.assertEqual(enforce_evolve_blocks(parent, child), expected)

    def test_mixed_eol_untouched_lines_keep_their_endings(self):
        original = 'DATA = """a\r\nb"""\nprint("hi")\n'
        child = self._apply(original, 'print("hi")', 'print("bye")')
        self.assertEqual(child, 'DATA = """a\r\nb"""\nprint("bye")\n')

    def test_crlf_source_with_isolated_lf_line_keeps_lf_line(self):
        original = "a = 1\r\nb = 2\nc = 3\r\n"
        self.assertEqual(self._apply(original, "a = 1", "a = 9"), "a = 9\r\nb = 2\nc = 3\r\n")

    def test_equal_length_replacement_keeps_each_line_ending(self):
        original = "a = 1\r\nb = 2\nc = 3"
        result = self._apply(original, "a = 1\nb = 2\nc = 3", "x = 1\ny = 2\nz = 3")
        self.assertEqual(result, "x = 1\r\ny = 2\nz = 3")

    def test_unequal_length_replacement_falls_back_to_first_eol(self):
        cases = [
            ("a = 1\r\nb = 2\nc = 3\r\n", "a = 1\nb = 2", "x = 1", "x = 1\r\nc = 3\r\n"),
            ("a = 1\nb = 2", "a = 1\nb = 2", "x = 1\ny = 2\nz = 3", "x = 1\ny = 2\nz = 3"),
            ("a = 1\r\nb = 2", "a = 1\nb = 2", "x = 1\ny = 2", "x = 1\r\ny = 2"),
        ]
        for original, search, replace, expected in cases:
            with self.subTest(original=original, replace=replace):
                self.assertEqual(self._apply(original, search, replace), expected)


class TestEvolveBlockParsing(unittest.TestCase):
    """Evolve block markers work with any comment syntax (#422)"""

    def test_python_markers(self):
        code = "a\n# EVOLVE-BLOCK-START\nb\n# EVOLVE-BLOCK-END\nc"
        self.assertEqual(parse_evolve_blocks(code), [(1, 3, "b")])

    def test_other_comment_syntaxes(self):
        for start, end in [
            ("// EVOLVE-BLOCK-START", "// EVOLVE-BLOCK-END"),
            ("//EVOLVE-BLOCK-START", "//EVOLVE-BLOCK-END"),
            ("// #EVOLVE-BLOCK-START", "// #EVOLVE-BLOCK-END"),
            ("/* EVOLVE-BLOCK-START */", "/* EVOLVE-BLOCK-END */"),
            ("-- EVOLVE-BLOCK-START", "-- EVOLVE-BLOCK-END"),
            ("% EVOLVE-BLOCK-START", "% EVOLVE-BLOCK-END"),
            ("    # EVOLVE-BLOCK-START", "    # EVOLVE-BLOCK-END"),
        ]:
            with self.subTest(start=start):
                code = f"int a;\n{start}\nint b;\n{end}\nint c;"
                self.assertEqual(parse_evolve_blocks(code), [(1, 3, "int b;")])

    def test_trailing_python_marker_still_supported(self):
        code = "a  # EVOLVE-BLOCK-START\nb\nc  # EVOLVE-BLOCK-END"
        self.assertEqual(parse_evolve_blocks(code), [(0, 2, "b")])

    def test_marker_word_inside_code_is_not_a_marker(self):
        code = 'msg = "EVOLVE-BLOCK-START"\nx = 1'
        self.assertEqual(parse_evolve_blocks(code), [])

    def test_multiple_blocks(self):
        code = "#EVOLVE-BLOCK-START\na\n#EVOLVE-BLOCK-END\nb\n#EVOLVE-BLOCK-START\nc\n#EVOLVE-BLOCK-END"
        self.assertEqual(parse_evolve_blocks(code), [(0, 2, "a"), (4, 6, "c")])


class TestEnforceEvolveBlocks(unittest.TestCase):
    """Edits outside evolve blocks are reverted when enforcement is on (#106, #422)"""

    PARENT = (
        "import os\n"
        "# EVOLVE-BLOCK-START\n"
        "def solve():\n"
        "    return 1\n"
        "# EVOLVE-BLOCK-END\n"
        "def reward():\n"
        "    return 0\n"
    )

    def test_inside_edits_are_kept(self):
        child = self.PARENT.replace("return 1", "return 2")
        self.assertEqual(enforce_evolve_blocks(self.PARENT, child), child)

    def test_outside_edits_are_reverted(self):
        child = (
            self.PARENT.replace("return 1", "return 2")
            .replace("return 0", "return 999")
            .replace("import os", "import os, sys")
        )
        expected = self.PARENT.replace("return 1", "return 2")
        self.assertEqual(enforce_evolve_blocks(self.PARENT, child), expected)

    def test_new_code_outside_blocks_is_dropped(self):
        child = "HACK = True\n" + self.PARENT.replace("return 1", "return 2") + "extra()\n"
        expected = self.PARENT.replace("return 1", "return 2")
        self.assertEqual(enforce_evolve_blocks(self.PARENT, child), expected)

    def test_block_can_grow_and_shrink(self):
        child = self.PARENT.replace("    return 1\n", "    x = 1\n    y = 2\n    return x + y\n")
        self.assertEqual(enforce_evolve_blocks(self.PARENT, child), child)
        child = self.PARENT.replace("def solve():\n    return 1\n", "")
        self.assertEqual(enforce_evolve_blocks(self.PARENT, child), child)

    def test_multiple_blocks_are_mapped_in_order(self):
        parent = "h\n// EVOLVE-BLOCK-START\na\n// EVOLVE-BLOCK-END\nm\n// EVOLVE-BLOCK-START\nb\n// EVOLVE-BLOCK-END\nt"
        child = "H\n// EVOLVE-BLOCK-START\nA\n// EVOLVE-BLOCK-END\nM\n// EVOLVE-BLOCK-START\nB\n// EVOLVE-BLOCK-END\nT"
        expected = "h\n// EVOLVE-BLOCK-START\nA\n// EVOLVE-BLOCK-END\nm\n// EVOLVE-BLOCK-START\nB\n// EVOLVE-BLOCK-END\nt"
        self.assertEqual(enforce_evolve_blocks(parent, child), expected)

    def test_marker_style_changes_keep_parent_markers(self):
        child = self.PARENT.replace("# EVOLVE-BLOCK-START", "#EVOLVE-BLOCK-START  ").replace(
            "return 1", "return 2"
        )
        expected = self.PARENT.replace("return 1", "return 2")
        self.assertEqual(enforce_evolve_blocks(self.PARENT, child), expected)

    def test_removed_markers_raise(self):
        child = self.PARENT.replace("# EVOLVE-BLOCK-END\n", "")
        with self.assertRaisesRegex(ValueError, "EVOLVE-BLOCK markers"):
            enforce_evolve_blocks(self.PARENT, child)

    def test_all_markers_removed_raise(self):
        child = "def solve():\n    return 2\n"
        with self.assertRaises(ValueError):
            enforce_evolve_blocks(self.PARENT, child)

    def test_extra_block_raises(self):
        child = self.PARENT + "# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n"
        with self.assertRaisesRegex(ValueError, "expected 1 evolve block"):
            enforce_evolve_blocks(self.PARENT, child)

    def test_nested_markers_raise(self):
        child = self.PARENT.replace("    return 1", "    # EVOLVE-BLOCK-START\n    return 1")
        with self.assertRaises(ValueError):
            enforce_evolve_blocks(self.PARENT, child)

    def test_parent_without_blocks_is_not_enforced(self):
        parent = "x = 1\n"
        self.assertEqual(enforce_evolve_blocks(parent, "y = 2\n"), "y = 2\n")

    def test_parent_with_malformed_blocks_is_not_enforced(self):
        parent = "# EVOLVE-BLOCK-START\nx = 1\n"
        self.assertEqual(enforce_evolve_blocks(parent, "y = 2\n"), "y = 2\n")

    def test_idempotent(self):
        child = self.PARENT.replace("return 1", "return 2").replace("return 0", "return 9")
        once = enforce_evolve_blocks(self.PARENT, child)
        self.assertEqual(enforce_evolve_blocks(self.PARENT, once), once)


class TestFormatDiffSummary(unittest.TestCase):
    """Tests for format_diff_summary showing actual diff content"""

    def test_single_line_changes(self):
        """Single-line changes should show inline format"""
        diff_blocks = [("x = 1", "x = 2")]
        result = format_diff_summary(diff_blocks)
        self.assertEqual(result, "Change 1: 'x = 1' to 'x = 2'")

    def test_multi_line_changes_show_actual_content(self):
        """Multi-line changes should show actual SEARCH/REPLACE content"""
        diff_blocks = [
            (
                "def old():\n    return False",
                "def new():\n    return True",
            )
        ]
        result = format_diff_summary(diff_blocks)
        # Should contain actual code, not "2 lines"
        self.assertIn("def old():", result)
        self.assertIn("return False", result)
        self.assertIn("def new():", result)
        self.assertIn("return True", result)
        self.assertIn("Replace:", result)
        self.assertIn("with:", result)
        # Should NOT contain generic line count
        self.assertNotIn("2 lines", result)

    def test_multiple_diff_blocks(self):
        """Multiple diff blocks should be numbered"""
        diff_blocks = [
            ("a = 1", "a = 2"),
            ("def foo():\n    pass", "def bar():\n    return 1"),
        ]
        result = format_diff_summary(diff_blocks)
        self.assertIn("Change 1:", result)
        self.assertIn("Change 2:", result)
        self.assertIn("'a = 1' to 'a = 2'", result)
        self.assertIn("def foo():", result)
        self.assertIn("def bar():", result)

    def test_configurable_max_line_len(self):
        """max_line_len parameter should control line truncation"""
        long_line = "x" * 50
        # Must be multi-line to trigger block format (single-line uses inline format)
        diff_blocks = [(long_line + "\nline2", "short\nline2")]
        # With default (100), no truncation
        result_default = format_diff_summary(diff_blocks)
        self.assertNotIn("...", result_default)
        # With max_line_len=30, should truncate the long line
        result_short = format_diff_summary(diff_blocks, max_line_len=30)
        self.assertIn("...", result_short)

    def test_configurable_max_lines(self):
        """max_lines parameter should control block truncation"""
        many_lines = "\n".join([f"line{i}" for i in range(20)])
        diff_blocks = [(many_lines, "replacement")]
        # With max_lines=10, should truncate
        result = format_diff_summary(diff_blocks, max_lines=10)
        self.assertIn("... (10 more lines)", result)

    def test_block_lines_basic_formatting(self):
        """Lines should be indented with 2 spaces"""
        lines = ["line1", "line2"]
        result = _format_block_lines(lines)
        self.assertEqual(result, "  line1\n  line2")

    def test_block_lines_long_line_truncation(self):
        """Lines over 100 chars should be truncated by default"""
        long_line = "x" * 150
        result = _format_block_lines([long_line])
        self.assertIn("...", result)
        self.assertLess(len(result.split("\n")[0]), 110)

    def test_block_lines_many_lines_truncation(self):
        """More than 30 lines should show truncation message by default"""
        lines = [f"line{i}" for i in range(50)]
        result = _format_block_lines(lines)
        self.assertIn("... (20 more lines)", result)
        self.assertEqual(len(result.split("\n")), 31)

    def test_block_lines_empty_input(self):
        """Empty input should return '(empty)'"""
        result = _format_block_lines([])
        self.assertEqual(result, "  (empty)")


if __name__ == "__main__":
    unittest.main()
