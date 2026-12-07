#!/usr/bin/env python3
"""Wrap a C++ solution in EVOLVE-BLOCK markers for OpenEvolve evolution.

Frontier-CS ships reference solutions only for some problems
(problems/0/examples/reference.cpp); for the rest, provide any seed solution
you have (hand-written or LLM-generated) as --src. The whole file becomes one
evolvable block: the checker validates the output format, so candidates that
break I/O simply score zero.

The generated header records where the seed came from (a path relative to
its repository root plus that repository's revision, when the source lives
in a git checkout). When the seed is copied from a licensed project, pass
its license notice as --notice so it is preserved in the generated file; the
checked-in initial_program.cpp reproduces byte for byte from:

  python make_initial.py --src <FCS>/algorithmic/problems/0/examples/reference.cpp --notice SEED_NOTICE.txt --out initial_program.cpp

(at Frontier-CS revision 61bfa6dd, the revision this example was built from).
"""

import argparse
import os
import subprocess


def _source_ref(src):
    """Best-effort provenance for the seed: path relative to its repo root
    (when it lives in a git checkout) plus the checkout's revision."""
    src = os.path.abspath(src)
    try:
        root = subprocess.run(
            ["git", "-C", os.path.dirname(src), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        rev = subprocess.run(
            ["git", "-C", os.path.dirname(src), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return src, ""
    if root and os.path.commonpath([root, src]) == root:
        path = os.path.relpath(src, root).replace(os.sep, "/")
        return path, f" (revision {rev})" if rev else ""
    return src, ""


def _render_notice(path):
    """Render a notice file as // comment lines (empty for no notice)."""
    if not path:
        return ""
    with open(path) as f:
        lines = [line.rstrip() for line in f.read().strip("\n").splitlines()]
    return "//\n" + "".join("// " + line + "\n" for line in lines) + "//\n"


HEADER = (
    "// Initial program for OpenEvolve on a Frontier-CS algorithmic-track problem.\n"
    "// Source: Frontier-CS repository, {src}{rev}, wrapped by make_initial.py.\n"
    "{notice}"
    "// The whole file is one EVOLVE-BLOCK: evolve freely, but the problem checker\n"
    "// scores the output, so broken I/O scores zero. The per-case time and memory\n"
    "// limits from the problem's config.yaml are enforced by the evaluator.\n"
    "// EVOLVE-BLOCK-START\n"
)

FOOTER = "// EVOLVE-BLOCK-END\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, help="seed C++ source file")
    parser.add_argument("--notice", help="license notice to embed as comments")
    parser.add_argument("--out", default="initial_program.cpp", help="output path")
    args = parser.parse_args()

    with open(args.src) as f:
        body = f.read()
    src_ref, rev = _source_ref(args.src)
    # Render everything (including the notice, which can fail on a mistyped
    # path) BEFORE opening the destination, so a bad --notice cannot truncate
    # an existing seed file.
    header = HEADER.format(src=src_ref, rev=rev, notice=_render_notice(args.notice))
    with open(args.out, "w") as f:
        f.write(header)
        f.write(body.rstrip("\n"))
        f.write("\n")
        f.write(FOOTER)
    print(
        "wrote "
        + args.out
        + " ("
        + str(len(body.splitlines()))
        + " source lines, one EVOLVE-BLOCK)"
    )


if __name__ == "__main__":
    main()
