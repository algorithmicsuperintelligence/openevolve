# EVOLVE-BLOCK-START
"""Linear fitting task for epsilon-lexicase parent selection.

W is a 6-parameter vector. The evaluator scores one metric per training
case (case_00 .. case_11) plus four holdout cases. Improve W so that every
training case error shrinks, especially the hard cases (case_08 .. case_11).
"""

W = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
# EVOLVE-BLOCK-END
