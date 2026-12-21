"""Re-score a solver program on a held-out problem size (n=96 instead of 64).

Checks that gains earned during evolution transfer beyond the training sizes:

    python heldout_check.py [program.py]     # default: best_program.py
"""

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_by_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    program = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "best_program.py")
    if not os.path.exists(program):
        sys.exit(f"no such program: {program}")
    evaluator = load_by_path(os.path.join(HERE, "evaluator.py"), "ml_solvers_evaluator")
    metrics, artifacts = evaluator.score_program(program, n=96)
    print(f"held-out grid size n=96, program: {os.path.basename(program)}")
    for name, detail in artifacts.items():
        print(f"  {name:24s} {detail}")
    print("  metrics:", {k: round(v, 4) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
