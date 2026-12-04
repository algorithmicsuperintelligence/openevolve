#!/usr/bin/env python3
"""Wrap a C++ solution in EVOLVE-BLOCK markers for OpenEvolve evolution.

Frontier-CS ships reference solutions only for some problems
(problems/0/examples/reference.cpp); for the rest, provide any seed solution
you have (hand-written or LLM-generated) as --src. The whole file becomes one
evolvable block: the checker validates the output format, so candidates that
break I/O simply score zero.

Usage:
  python make_initial.py --src /path/to/Frontier-CS/algorithmic/problems/0/examples/reference.cpp \
      --out initial_program.cpp
"""

import argparse
import os

HEADER = """\
// Initial program for OpenEvolve on a Frontier-CS algorithmic-track problem.
// Source: {src}
// The whole file is one EVOLVE-BLOCK: evolve freely, but the problem checker
// scores the output, so broken I/O scores zero. The per-case time limit from
// the problem's config.yaml is enforced by the evaluator.
// EVOLVE-BLOCK-START
"""

FOOTER = """\
// EVOLVE-BLOCK-END
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, help="seed C++ source file")
    parser.add_argument("--out", default="initial_program.cpp", help="output path")
    args = parser.parse_args()

    with open(args.src) as f:
        body = f.read()
    with open(args.out, "w") as f:
        f.write(HEADER.format(src=os.path.abspath(args.src)))
        f.write(body.rstrip("\n"))
        f.write("\n")
        f.write(FOOTER)
    print(f"wrote {args.out} ({len(body.splitlines())} source lines, one EVOLVE-BLOCK)")


if __name__ == "__main__":
    main()
