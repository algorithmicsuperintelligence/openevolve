"""
Utilities for code parsing, diffing, and manipulation
"""

import re
from typing import Dict, List, Optional, Tuple, Union

_STANDARD_DIFF_PATTERN = r"<<<<<<< SEARCH\n(.*?)=======\n(.*?)>>>>>>> REPLACE"
_STANDARD_DIFF_MARKER = re.compile(
    r"^[ \t]*(<<<<<<< SEARCH|=======|>>>>>>> REPLACE)[ \t]*\r?$", re.MULTILINE
)

# A marker line starts with any comment syntax (#, //, /*, --, %, <!--, ...)
# followed by the marker token, so evolve blocks work in any language.
_EVOLVE_MARKER = re.compile(r"^\W*EVOLVE-BLOCK-(START|END)\b")


def _evolve_marker(line: str) -> Optional[str]:
    """Return "START" or "END" if the line is an evolve block marker"""
    match = _EVOLVE_MARKER.match(line)
    if match:
        return match.group(1)
    # Also accept a trailing Python-style marker comment, as before
    if "# EVOLVE-BLOCK-START" in line:
        return "START"
    if "# EVOLVE-BLOCK-END" in line:
        return "END"
    return None


def _split_lines_plain(text: str) -> List[str]:
    """Split text into lines with CRLF line endings normalized to LF"""
    return text.replace("\r\n", "\n").split("\n")


def _split_lines_keepends(text: str) -> List[str]:
    """Split text on LF into lines that keep their original line endings"""
    parts = text.split("\n")
    return [part + "\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def _line_eol(line: str) -> str:
    """Return the line terminator of a line, or "" if it has none"""
    return "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")


def _replace_span(
    raw_lines: List[str],
    start: int,
    old_count: int,
    new_lines: List[str],
    default_eol: str,
) -> None:
    """Replace a span in EOL-terminated lines, keeping replaced lines' endings"""
    eols = [_line_eol(line) for line in raw_lines[start : start + old_count]]
    # Empty text has no raw lines, yet a blank SEARCH still matches it as one empty
    # line: treat the missing lines as having no terminator
    eols += [""] * (old_count - len(eols))
    if len(new_lines) == old_count:
        replacement = [line + eol for line, eol in zip(new_lines, eols)]
    else:
        eol = next((e for e in eols if e), default_eol)
        replacement = [line + eol for line in new_lines]
        if replacement and eols and not eols[-1]:
            replacement[-1] = new_lines[-1]
    raw_lines[start : start + old_count] = replacement


def parse_evolve_blocks(code: str) -> List[Tuple[int, int, str]]:
    """
    Parse evolve blocks from code

    Args:
        code: Source code with evolve blocks

    Returns:
        List of tuples (start_line, end_line, block_content)
    """
    lines = _split_lines_plain(code)
    blocks = []

    in_block = False
    start_line = -1
    block_content = []

    for i, line in enumerate(lines):
        marker = _evolve_marker(line)
        if marker == "START":
            in_block = True
            start_line = i
            block_content = []
        elif marker == "END" and in_block:
            in_block = False
            blocks.append((start_line, i, "\n".join(block_content)))
        elif in_block:
            block_content.append(line)

    return blocks


def _split_evolve_regions(code: str) -> Optional[Tuple[List[str], List[str]]]:
    """
    Split code into (text outside blocks, raw inner block text)

    Outside segments include their marker lines with original line endings, so
    interleaving them with block text keeps outside text byte-identical.
    Returns None if the markers are nested or unmatched.
    """
    raw_lines = _split_lines_keepends(code)
    outside_spans: List[Tuple[int, int]] = []
    block_spans: List[Tuple[int, int]] = []
    segment_start = 0
    open_line: Optional[int] = None

    for i, line in enumerate(raw_lines):
        marker = _evolve_marker(line)
        if marker == "START":
            if open_line is not None:
                return None
            outside_spans.append((segment_start, i + 1))
            open_line = i
        elif marker == "END":
            if open_line is None:
                return None
            block_spans.append((open_line + 1, i))
            segment_start = i
            open_line = None

    if open_line is not None:
        return None
    outside_spans.append((segment_start, len(raw_lines)))
    return (
        ["".join(raw_lines[a:b]) for a, b in outside_spans],
        ["".join(raw_lines[a:b]) for a, b in block_spans],
    )


def enforce_evolve_blocks(original_code: str, new_code: str) -> str:
    """
    Keep everything outside the evolve blocks identical to the original code

    The evolve block contents of new_code are placed back into the original
    code, so edits made outside the blocks are reverted. If the original code
    has no well-formed evolve blocks, new_code is returned unchanged.

    Args:
        original_code: Code whose evolve block markers define the editable regions
        new_code: Code proposed by the LLM

    Returns:
        new_code with every region outside the evolve blocks restored

    Raises:
        ValueError: new_code does not keep the same number of well-formed
            evolve blocks, so its edits cannot be mapped back.
    """
    original = _split_evolve_regions(original_code)
    if original is None or not original[1]:
        return new_code

    proposed = _split_evolve_regions(new_code)
    if proposed is None or len(proposed[1]) != len(original[1]):
        raise ValueError(
            "EVOLVE-BLOCK markers were changed or removed; "
            f"expected {len(original[1])} evolve block(s)"
        )

    outside, parent_blocks = original
    _, proposed_blocks = proposed
    default_eol = "\r\n" if "\r\n" in original_code else "\n"
    parts: List[str] = []
    for i, proposed_block in enumerate(proposed_blocks):
        parts.append(outside[i])
        nl = parent_blocks[i].find("\n")
        if nl == -1:
            block_eol = default_eol
        elif nl > 0 and parent_blocks[i][nl - 1] == "\r":
            block_eol = "\r\n"
        else:
            block_eol = "\n"
        new_lines = _split_lines_plain(proposed_block)[:-1]
        if new_lines:
            parts.append(block_eol.join(new_lines) + block_eol)
    parts.append(outside[-1])
    return "".join(parts)


def _join_lines_for_search(lines: List[str]) -> str:
    """Join lines with leading and trailing '\\n' for exact line-boundary str.find."""
    return "\n" + "\n".join(lines) + "\n"


def _find_sublist_lines(hay_joined: str, search_lines: List[str]) -> int:
    """Find the first contiguous line-slice match using CPython's C str.find.

    Because neither the lines in ``hay_joined`` nor ``search_lines`` contain
    '\\n', matching ``'\\n' + '\\n'.join(search_lines) + '\\n'`` in ``hay_joined``
    corresponds 1-to-1 with whole-line boundaries. The 0-based starting line
    index equals ``hay_joined.count('\\n', 0, pos)``.
    """
    needle = "\n" + "\n".join(search_lines) + "\n"
    pos = hay_joined.find(needle)
    if pos < 0:
        return -1
    return hay_joined.count("\n", 0, pos)


class _LineHaystack:
    """Reusable exact + trailing-whitespace-insensitive line search index.

    Builds the exact '\\n'-delimited haystack once and builds the rstripped
    haystack lazily only if an exact search misses, avoiding O(L * S) repeated
    rstrip() scans across multiple diff blocks.
    """

    __slots__ = ("_lines", "_exact_joined", "_stripped_joined")

    def __init__(self, lines: List[str]) -> None:
        self._lines = lines
        self._exact_joined: Optional[str] = None
        self._stripped_joined: Optional[str] = None

    def find(self, search_lines: List[str]) -> int:
        if not any(line.strip() for line in search_lines):
            return -1 if any(line.strip() for line in self._lines) else 0
        if len(search_lines) > len(self._lines):
            return -1

        exact = self._exact_joined
        if exact is None:
            exact = _join_lines_for_search(self._lines)
            self._exact_joined = exact
        idx = _find_sublist_lines(exact, search_lines)
        if idx >= 0:
            return idx

        stripped = self._stripped_joined
        if stripped is None:
            stripped = _join_lines_for_search(list(map(str.rstrip, self._lines)))
            self._stripped_joined = stripped
        return _find_sublist_lines(stripped, list(map(str.rstrip, search_lines)))

    def replace(self, start: int, old_count: int, new_lines: List[str]) -> None:
        self._lines[start : start + old_count] = new_lines
        self._exact_joined = None
        self._stripped_joined = None


def _find_search_lines(lines: List[str], search_lines: List[str]) -> int:
    """
    Find the first occurrence of search_lines in lines

    Matches exactly first, then ignoring trailing whitespace on each line, since
    LLMs often drop or add trailing spaces in SEARCH text. Returns -1 if absent.

    Blank search_lines only match when all of lines is blank. They name no place in
    other text, where the first blank line can be anywhere, such as in a docstring.
    """
    if not any(line.strip() for line in search_lines):
        return -1 if any(line.strip() for line in lines) else 0

    return _LineHaystack(lines).find(search_lines)


def apply_diff(
    original_code: str,
    diff_text: str,
    diff_pattern: str = _STANDARD_DIFF_PATTERN,
) -> str:
    """
    Apply a diff to the original code

    Args:
        original_code: Original source code
        diff_text: Diff in the SEARCH/REPLACE format
        diff_pattern: Regex pattern for the SEARCH/REPLACE format

    Returns:
        Modified code
    """
    return apply_diff_blocks(original_code, extract_diffs(diff_text, diff_pattern))[0]


def extract_diffs(
    diff_text: str, diff_pattern: str = _STANDARD_DIFF_PATTERN
) -> List[Tuple[str, str]]:
    """
    Extract diff blocks from the diff text

    Args:
        diff_text: Diff in the SEARCH/REPLACE format
        diff_pattern: Regex pattern for the SEARCH/REPLACE format

    Returns:
        List of tuples (search_text, replace_text)

    Raises:
        ValueError: The standard SEARCH/REPLACE response has an extra or
            unmatched delimiter line. Custom diff patterns retain their own grammar.
    """
    if diff_pattern == _STANDARD_DIFF_PATTERN:
        return _extract_standard_diffs(diff_text)
    matches = re.finditer(diff_pattern, diff_text, re.DOTALL)
    return [(match.group(1).rstrip(), match.group(2).rstrip()) for match in matches]


def _extract_standard_diffs(diff_text: str) -> List[Tuple[str, str]]:
    """
    Extract SEARCH/REPLACE blocks delimited by whole marker lines

    A marker only counts on a line of its own, so code such as a "# =====" banner
    comment stays part of a block. Every marker line in the response is checked
    before any block is returned: a permissive match could otherwise absorb a
    second separator into replacement text and insert it as code.
    """
    markers = ["<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE"]
    blocks: List[Tuple[str, str]] = []
    texts: List[str] = []  # SEARCH and REPLACE text of the block being read
    expected = 0
    section_start = 0
    for marker in _STANDARD_DIFF_MARKER.finditer(diff_text):
        token = marker.group(1)
        if token != markers[expected]:
            if token == markers[1] and expected == 2:
                raise ValueError("Malformed SEARCH/REPLACE delimiter sequence")
            raise ValueError("Unmatched SEARCH/REPLACE delimiter outside a diff block")
        if expected > 0:
            section = diff_text[section_start : marker.start()]
            texts.append(section.replace("\r\n", "\n").rstrip())
        # A section's text starts on the line after its marker
        section_start = marker.end() + 1
        expected = (expected + 1) % 3
        if expected == 0:
            blocks.append((texts[0], texts[1]))
            texts = []
    if expected:
        raise ValueError("Unmatched SEARCH/REPLACE delimiter outside a diff block")
    return blocks


def parse_full_rewrite(llm_response: str, language: str = "python") -> Optional[str]:
    """
    Extract a full rewrite from an LLM response

    Args:
        llm_response: Response from the LLM
        language: Programming language

    Returns:
        Extracted code or None if not found
    """
    # Prefer matching a closing fence on its own line so triple backticks embedded inside
    # Python docstrings/string literals do not prematurely truncate the code block.
    standalone_lang_pattern = (
        r"```" + re.escape(language) + r"[ \t]*\r?\n(.*?)\r?\n[ \t]*```[ \t]*(?:\r?\n|$)"
    )
    matches = re.findall(standalone_lang_pattern, llm_response, re.DOTALL)
    if matches:
        return matches[0].strip()

    code_block_pattern = r"```" + re.escape(language) + r"[ \t]*\r?\n(.*?)```"
    matches = re.findall(code_block_pattern, llm_response, re.DOTALL)

    if matches:
        return matches[0].strip()

    # Fallback to any code block, without its language tag if it has one
    standalone_any_pattern = r"```(?:[^\s`]*[ \t]*\r?\n)?(.*?)\r?\n[ \t]*```[ \t]*(?:\r?\n|$)"
    matches = re.findall(standalone_any_pattern, llm_response, re.DOTALL)
    if matches:
        return matches[0].strip()

    code_block_pattern = r"```(?:[^\s`]*[ \t]*\r?\n)?(.*?)```"
    matches = re.findall(code_block_pattern, llm_response, re.DOTALL)

    if matches:
        return matches[0].strip()

    # Fallback to plain text
    return llm_response


def _format_block_lines(lines: List[str], max_line_len: int = 100, max_lines: int = 30) -> str:
    """Format a block of lines for diff summary: show all lines (truncated per line, optional cap)."""
    truncated = []
    for line in lines[:max_lines]:
        s = line.rstrip()
        if len(s) > max_line_len:
            s = s[: max_line_len - 3] + "..."
        truncated.append("  " + s)
    if len(lines) > max_lines:
        truncated.append(f"  ... ({len(lines) - max_lines} more lines)")
    return "\n".join(truncated) if truncated else "  (empty)"


def format_diff_summary(
    diff_blocks: List[Tuple[str, str]],
    max_line_len: int = 100,
    max_lines: int = 30,
) -> str:
    """
    Create a human-readable summary of the diff.
    For multi-line blocks, shows the full search and replace content (all lines).

    Args:
        diff_blocks: List of (search_text, replace_text) tuples
        max_line_len: Maximum characters per line before truncation (default: 100)
        max_lines: Maximum lines per SEARCH/REPLACE block (default: 30)

    Returns:
        Summary string
    """
    summary = []

    for i, (search_text, replace_text) in enumerate(diff_blocks):
        search_lines = search_text.strip().split("\n")
        replace_lines = replace_text.strip().split("\n")

        if len(search_lines) == 1 and len(replace_lines) == 1:
            summary.append(f"Change {i+1}: '{search_lines[0]}' to '{replace_lines[0]}'")
        else:
            search_block = _format_block_lines(search_lines, max_line_len, max_lines)
            replace_block = _format_block_lines(replace_lines, max_line_len, max_lines)
            summary.append(f"Change {i+1}: Replace:\n{search_block}\nwith:\n{replace_block}")

    return "\n".join(summary)


def calculate_edit_distance(code1: str, code2: str) -> int:
    """
    Calculate the Levenshtein edit distance between two code snippets

    Uses Myers' (1999) bit-parallel algorithm over Python arbitrary-precision
    integers after trimming common prefix/suffix, running in O(m * ceil(n / w))
    time and O(n) bits of memory instead of an O(m * n) 2D DP table.

    Args:
        code1: First code snippet
        code2: Second code snippet

    Returns:
        Edit distance (number of operations needed to transform code1 into code2)
    """
    if code1 == code2:
        return 0

    start = 0
    end1, end2 = len(code1), len(code2)
    min_len = end1 if end1 < end2 else end2
    while start < min_len and code1[start] == code2[start]:
        start += 1
    while end1 > start and end2 > start and code1[end1 - 1] == code2[end2 - 1]:
        end1 -= 1
        end2 -= 1

    s1 = code1[start:end1]
    s2 = code2[start:end2]
    if len(s1) < len(s2):
        s1, s2 = s2, s1

    m, n = len(s1), len(s2)
    if n == 0:
        return m
    if n == 1:
        return m - 1 if s2 in s1 else m

    peq: Dict[str, int] = {}
    bit = 1
    for ch in s2:
        peq[ch] = peq.get(ch, 0) | bit
        bit <<= 1

    mask = (1 << n) - 1
    pv = mask
    mv = 0
    score = n
    high_bit = 1 << (n - 1)
    peq_get = peq.get

    for ch in s1:
        eq = peq_get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        # Use mask ^ x (non-negative) instead of ~x to avoid signed big-int conversions
        ph = mv | (mask ^ (xh | pv))
        mh = pv & xh
        if ph & high_bit:
            score += 1
        elif mh & high_bit:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (mask ^ (xv | ph))
        mv = ph & xv

    return score


# C/C++ preprocessor includes, entry points, templates, and class inheritance,
# which can appear alongside `class` declarations that otherwise match Python's
# generic `class` signature or JavaScript's `class Name {` signature
_CPP_SIGNATURE = re.compile(
    r'^(#include\s*[<"]|(?:int|void)\s+main\s*\(|template\s*<'
    r"|class\s+\w+\s*(?:final\s*)?:\s*(?:public|private|protected|virtual)\b)",
    re.MULTILINE,
)

# ES module imports/exports and brace-bodied classes, which Python never uses
_JS_MODULE_OR_CLASS = re.compile(
    r"^(import\s[^\n]*\bfrom\s*['\"]|import\s*['\"{*]|export\s"
    r"|class\s+\w+(\s+extends\s+[\w.]+)?\s*\{)",
    re.MULTILINE,
)

# Rust functions, `pub` items, `use` paths and impl blocks, none of which start a
# line in the other detected languages
_RUST_SIGNATURE = re.compile(
    r"^(module|(pub(\([^)]*\))?\s+)?fn\s|let mut\s|impl\b"
    r"|pub(\([^)]*\))?\s+(struct|enum|trait|mod|const|static|type|use)\s|use\s+\w+::)",
    re.MULTILINE,
)


def extract_code_language(code: str) -> str:
    """
    Try to determine the language of a code snippet

    Args:
        code: Code snippet

    Returns:
        Detected language or "unknown"
    """
    # Look for common language signatures
    # Java imports, C++ classes, and JavaScript ES module imports/classes also
    # match Python's generic import and class signatures.
    if (
        re.search(r"^(import|from|def|class)\s", code, re.MULTILINE)
        and not re.search(r"^(package\s+[\w.]+\s*;|public class\s)", code, re.MULTILINE)
        and not _CPP_SIGNATURE.search(code)
        and not _JS_MODULE_OR_CLASS.search(code)
    ):
        return "python"
    elif re.search(r"^(package|import java|public class)", code, re.MULTILINE):
        return "java"
    elif _CPP_SIGNATURE.search(code) or re.search(
        r"^(#include|int main|void main)", code, re.MULTILINE
    ):
        return "cpp"
    # Rust items are checked before JavaScript, whose signature also matches a
    # top-level Rust `const` or `let`.
    elif _RUST_SIGNATURE.search(code):
        return "rust"
    elif re.search(
        r"^(function|var|let|const|console\.log)", code, re.MULTILINE
    ) or _JS_MODULE_OR_CLASS.search(code):
        return "javascript"
    elif re.search(r"^(SELECT|CREATE TABLE|INSERT INTO)", code, re.MULTILINE):
        return "sql"

    return "unknown"


def _can_apply_linewise(haystack_lines: List[str], needle_lines: List[str]) -> bool:
    if not needle_lines:
        return False
    return _find_search_lines(haystack_lines, needle_lines) >= 0


def apply_diff_blocks(original_text: str, diff_blocks: List[Tuple[str, str]]) -> Tuple[str, int]:
    """
    Apply diff blocks line-wise and return (new_text, applied_count)
    """
    if not diff_blocks:
        return original_text, 0

    raw_lines = _split_lines_keepends(original_text)
    lines = [line.rstrip("\r\n") for line in raw_lines]
    haystack = _LineHaystack(lines)
    default_eol = "\r\n" if "\r\n" in original_text else "\n"
    applied = 0

    for search_text, replace_text in diff_blocks:
        search_lines = _split_lines_plain(search_text)
        replace_lines = _split_lines_plain(replace_text)

        i = haystack.find(search_lines)
        if i >= 0:
            old_count = len(search_lines)
            _replace_span(raw_lines, i, old_count, replace_lines, default_eol)
            haystack.replace(i, old_count, replace_lines)
            applied += 1

    return "".join(raw_lines), applied


def split_diffs_by_target(
    diff_blocks: List[Tuple[str, str]],
    *,
    code_text: str,
    changes_description_text: str,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    Route diff blocks using the same exact-then-trailing-whitespace matching as
    application. Returns (code_blocks, changes_desc_blocks, unmatched_blocks).

    If a SEARCH matches both targets, it's ambiguous and we raise error
    """
    code_lines = _split_lines_plain(code_text)
    desc_lines = _split_lines_plain(changes_description_text)
    code_haystack = _LineHaystack(code_lines)
    desc_haystack = _LineHaystack(desc_lines)

    code_blocks: List[Tuple[str, str]] = []
    desc_blocks: List[Tuple[str, str]] = []
    unmatched: List[Tuple[str, str]] = []

    for search_text, replace_text in diff_blocks:
        search_lines = _split_lines_plain(search_text)

        matches_code = bool(search_lines) and code_haystack.find(search_lines) >= 0
        matches_desc = bool(search_lines) and desc_haystack.find(search_lines) >= 0

        if matches_code and matches_desc:
            raise ValueError(
                "Ambiguous diff block: SEARCH matches both code and changes_description"
            )
        if matches_code:
            code_blocks.append((search_text, replace_text))
        elif matches_desc:
            desc_blocks.append((search_text, replace_text))
        else:
            unmatched.append((search_text, replace_text))

    return code_blocks, desc_blocks, unmatched
