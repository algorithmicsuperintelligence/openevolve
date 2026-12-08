"""
Tests for examples/frontiercs (Frontier-CS algorithmic-track benchmark).

Builds a self-contained fixture problem (config + checker + test cases) in a
temp directory - no Frontier-CS checkout is required - and verifies the
evaluator contract: correct solutions score full points, partial solutions
score partial points, compile failures / crashes / timeouts score zero
without hanging the evaluator, case selection honors num_cases and full,
interactive problems are rejected with an explanatory artifact, and the
problem statement is exported as an artifact for the prompt.
"""

import importlib.util
import os
import shutil
import sys
import tempfile
import time
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXAMPLE_DIR = os.path.join(REPO_ROOT, "examples", "frontiercs")
EVALUATOR_PATH = os.path.join(EXAMPLE_DIR, "evaluator.py")

GOOD_CPP = """
#include <bits/stdc++.h>
int main(){int k; if(!(std::cin>>k)) return 0; std::vector<int> v(k);
for(auto &x:v) std::cin>>x; std::sort(v.begin(), v.end());
for(int x:v) std::cout<<x<<"\\n"; return 0;}
"""

HALF_CPP = """
#include <bits/stdc++.h>
int main(){int k; if(!(std::cin>>k)) return 0; std::vector<int> v(k);
for(auto &x:v) std::cin>>x; std::sort(v.begin(), v.end());
for(int i=0;i<(k+1)/2;i++) std::cout<<v[i]<<"\\n"; return 0;}
"""

CRASH_CPP = """
#include <bits/stdc++.h>
int main(){int k; std::cin>>k; std::exit(1);}
"""

CRASH_AFTER_OUTPUT_CPP = """
#include <bits/stdc++.h>
int main(){int k; if(!(std::cin>>k)) return 0; std::vector<int> v(k);
for(auto &x:v) std::cin>>x; std::sort(v.begin(), v.end());
for(int x:v) std::cout<<x<<"\\n"; std::cout.flush(); std::exit(3);}
"""

GOOD_ON_CASE1_CPP = """
#include <bits/stdc++.h>
int main(){int k; if(!(std::cin>>k)) return 0;
if(k == 4) std::exit(1);  // crash on the second fixture case
std::vector<int> v(k);
for(auto &x:v) std::cin>>x; std::sort(v.begin(), v.end());
for(int x:v) std::cout<<x<<"\\n"; return 0;}
"""

BROKEN_CPP = "int main( { this does not compile\n"

SLOW_CPP = """
#include <bits/stdc++.h>
int main(){int k; std::cin>>k; while(true){} }
"""

CHK_CC = """
#include <bits/stdc++.h>
// Minimal testlib-free checker: points = positional match fraction with the
// answer, printed to stderr like a testlib _pc verdict. Empty participant
// output yields no points line (a verdict instead), like testlib.
int main(int argc, char** argv){
    if(argc < 4){ std::cerr << "usage: chk in out ans\\n"; return 3; }
    std::ifstream out(argv[2]), ans(argv[3]);
    std::vector<long long> a, b; long long x;
    while(ans >> x) a.push_back(x);
    while(out >> x) b.push_back(x);
    if(b.empty()){ std::cerr << "wrong answer empty output\\n"; return 1; }
    size_t hit = 0;
    for(size_t i = 0; i < a.size() && i < b.size(); ++i) if(a[i] == b[i]) ++hit;
    std::cerr << "points " << std::fixed << std::setprecision(6)
              << (double)hit / (double)a.size() << "\\n";
    return 7;
}
"""

OK_CHK_CC = """
#include <bits/stdc++.h>
// testlib _ok style: exit 0 with an ok line (full score), like Frontier-CS
// problem 11's checker for a correct answer.
int main(int argc, char** argv){
    if(argc < 4){ std::cerr << "usage: chk in out ans\\n"; return 3; }
    std::ifstream out(argv[2]), ans(argv[3]);
    std::vector<long long> a, b; long long x;
    while(ans >> x) a.push_back(x);
    while(out >> x) b.push_back(x);
    if(a == b){ std::cerr << "ok sorted\\n"; return 0; }
    std::cerr << "wrong answer not sorted\\n"; return 1;
}
"""

JUNK_CHK_CC = """
#include <bits/stdc++.h>
// A checker whose partial-credit verdict carries a malformed numeric token:
// "points 0.5junk" on exit 7 must not be parsed as 0.5.
int main(int argc, char** argv){
    std::cerr << "points 0.5junk\\n"; return 7;
}
"""

LYING_CHK_CC = """
#include <bits/stdc++.h>
// A misbehaving checker: emits a well-formed "points 1.0" verdict but exits
// 1 (failure). The old parser accepted the score; the exit-code gate must
// reject it.
int main(int argc, char** argv){
    std::cerr << "points 1.0\\n"; return 1;
}
"""

PROBLEM_CONFIG = """\
type: default
checker: chk.cc
time: 1s
memory: 256m
subtasks:
- score: 100
  n_cases: 2
"""

STATEMENT = "# Sort the numbers\\n\\nRead k integers and print them sorted.\\n"


class FrontierCSExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("g++"):
            raise unittest.SkipTest("g++ not available")
        cls.tmp = tempfile.mkdtemp(prefix="fcs-test-")
        cls.problem_dir = os.path.join(cls.tmp, "problems", "fixture")
        testdata = os.path.join(cls.problem_dir, "testdata")
        os.makedirs(testdata)
        with open(os.path.join(cls.problem_dir, "config.yaml"), "w") as f:
            f.write(PROBLEM_CONFIG)
        with open(os.path.join(cls.problem_dir, "chk.cc"), "w") as f:
            f.write(CHK_CC)
        with open(os.path.join(cls.problem_dir, "statement.txt"), "w") as f:
            f.write(STATEMENT)
        with open(os.path.join(testdata, "1.in"), "w") as f:
            f.write("5\n3 1 4 1 5\n")
        with open(os.path.join(testdata, "1.ans"), "w") as f:
            f.write("1\n1\n3\n4\n5\n")
        with open(os.path.join(testdata, "2.in"), "w") as f:
            f.write("4\n9 2 7 2\n")
        with open(os.path.join(testdata, "2.ans"), "w") as f:
            f.write("2\n2\n7\n9\n")

        cls.candidates = {}
        for name, src in [
            ("good", GOOD_CPP),
            ("half", HALF_CPP),
            ("crash", CRASH_CPP),
            ("crash_after_output", CRASH_AFTER_OUTPUT_CPP),
            ("good_on_case1", GOOD_ON_CASE1_CPP),
            ("broken", BROKEN_CPP),
            ("slow", SLOW_CPP),
        ]:
            path = os.path.join(cls.tmp, f"{name}.cpp")
            with open(path, "w") as f:
                f.write(src)
            cls.candidates[name] = path

        spec = importlib.util.spec_from_file_location("fcs_evaluator", EVALUATOR_PATH)
        assert spec is not None and spec.loader is not None
        cls.evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.evaluator)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def evaluate(self, name, **kwargs):
        kwargs.setdefault("problem_dir", self.problem_dir)
        return self.evaluator.evaluate(self.candidates[name], **kwargs)

    def test_good_solution_scores_full(self):
        result = self.evaluate("good")
        self.assertEqual(result.metrics["valid"], 1.0)
        self.assertEqual(result.metrics["combined_score"], 1.0)
        self.assertEqual(result.metrics["num_cases_used"], 2.0)

    def test_partial_solution_scores_partial(self):
        result = self.evaluate("half")
        # case 1: 3 of 5 lines correct (0.6), case 2: 2 of 4 (0.5)
        self.assertEqual(result.metrics["valid"], 1.0)
        self.assertAlmostEqual(result.metrics["combined_score"], 0.55, places=6)
        self.assertAlmostEqual(result.metrics["min_points"], 0.5, places=6)

    def test_compile_failure_scores_zero(self):
        result = self.evaluate("broken")
        self.assertEqual(result.metrics["combined_score"], 0.0)
        self.assertEqual(result.metrics["valid"], 0.0)
        self.assertIn("compile_error", result.artifacts)

    def test_crash_scores_zero(self):
        result = self.evaluate("crash")
        self.assertEqual(result.metrics["combined_score"], 0.0)
        self.assertEqual(result.metrics["valid"], 0.0)

    def test_crash_after_output_scores_zero(self):
        # Writes the fully correct answer, then exits 3: the run failed, so
        # the case scores zero even though the checker would accept the file.
        result = self.evaluate("crash_after_output")
        self.assertEqual(result.metrics["combined_score"], 0.0)
        self.assertEqual(result.metrics["valid"], 0.0)
        self.assertIn("candidate failed", result.artifacts.get("verdicts", ""))

    def test_mixed_outcome_min_points_counts_failures(self):
        # Scores 1.0 on case 1, crashes on case 2: min_points must be 0
        # (failures count as zero), not 1.0.
        result = self.evaluate("good_on_case1")
        self.assertAlmostEqual(result.metrics["combined_score"], 0.5, places=6)
        self.assertEqual(result.metrics["min_points"], 0.0)
        self.assertEqual(result.metrics["valid"], 0.0)

    def test_ok_verdict_checker_scores_full(self):
        # A testlib _ok-style checker (exit 0 + ok line) scores full points.
        ok_dir = self._clone_fixture("ok_problem", checker_src=OK_CHK_CC)
        result = self.evaluator.evaluate(self.candidates["good"], problem_dir=ok_dir)
        self.assertEqual(result.metrics["combined_score"], 1.0)
        self.assertEqual(result.metrics["valid"], 1.0)

    def test_failure_diagnostics_are_not_scored(self):
        # A checker that emits a well-formed "points 1.0" verdict but exits 1
        # (failure) must not be scored: only exit 7 (points) and exit 0 (ok)
        # are accepted verdicts. The old parser would have scored it 1.0.
        lying_dir = self._clone_fixture("lying_problem", checker_src=LYING_CHK_CC)
        result = self.evaluator.evaluate(self.candidates["good"], problem_dir=lying_dir)
        self.assertEqual(result.metrics["combined_score"], 0.0)
        self.assertEqual(result.metrics["valid"], 0.0)
        self.assertIn("points 1.0", result.artifacts.get("verdicts", ""))

    def test_malformed_points_token_is_rejected(self):
        # Exit 7 with "points 0.5junk": the incomplete numeric token must
        # not be parsed as 0.5 - the case fails instead.
        junk_dir = self._clone_fixture("junk_problem", checker_src=JUNK_CHK_CC)
        result = self.evaluator.evaluate(self.candidates["good"], problem_dir=junk_dir)
        self.assertEqual(result.metrics["combined_score"], 0.0)
        self.assertEqual(result.metrics["valid"], 0.0)

    @unittest.skipIf(
        sys.platform == "darwin", "macOS has no address-space cap to reject (RLIMIT_AS)"
    )
    def test_rejected_limit_prevents_the_run(self):
        # The launcher chains its ulimit settings with && so a rejected
        # limit must prevent the candidate from running at all, rather than
        # running it without the cap. This exercises the evaluator's real
        # _run_case path: the child interpreter first lowers its own hard
        # address-space cap (modeling an inherited lower hard limit), then
        # _run_case asks for a 256 MiB cap; the launcher's ulimit is
        # rejected, the sentinel never executes, and the case fails.
        import subprocess as _sp
        import sys
        import tempfile as _tf
        import textwrap

        with _tf.TemporaryDirectory() as tmp:
            marker = os.path.join(tmp, "ran")
            sentinel = os.path.join(tmp, "sentinel.sh")
            with open(sentinel, "w") as f:
                f.write("#!/bin/sh\ntouch %s\n" % marker)
            os.chmod(sentinel, 0o755)
            case_in = os.path.join(self.tmp, "problems", "fixture", "testdata", "1.in")
            case_ans = os.path.join(self.tmp, "problems", "fixture", "testdata", "1.ans")
            child = os.path.join(tmp, "child.py")
            with open(child, "w") as f:
                f.write(textwrap.dedent("""
                        import importlib.util
                        import resource
                        import sys
                        import types

                        cap = 128 * 1024 * 1024
                        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

                        # _run_case needs no openevolve machinery; stub the
                        # one module-level import so the child stays tiny
                        # under the address-space cap.
                        pkg = types.ModuleType("openevolve")
                        sub = types.ModuleType("openevolve.evaluation_result")

                        class EvaluationResult:
                            pass

                        sub.EvaluationResult = EvaluationResult
                        pkg.evaluation_result = sub
                        sys.modules["openevolve"] = pkg
                        sys.modules["openevolve.evaluation_result"] = sub

                        spec = importlib.util.spec_from_file_location("ev", sys.argv[1])
                        ev = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(ev)
                        points, verdict = ev._run_case(
                            sys.argv[2], "/bin/true", sys.argv[3], sys.argv[4],
                            2.0, 256.0, sys.argv[5],
                        )
                        print("RESULT %r %r" % (points, verdict))
                        """))
            workdir = os.path.join(tmp, "work")
            os.makedirs(workdir)
            proc = _sp.run(
                [sys.executable, child, EVALUATOR_PATH, sentinel, case_in, case_ans, workdir],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("RESULT", proc.stdout)
            self.assertIn("None", proc.stdout)  # no points: the case failed
            self.assertFalse(os.path.exists(marker), "candidate ran despite a rejected limit")

    def _clone_fixture(self, name, checker_src):
        directory = os.path.join(self.tmp, "problems", name)
        os.makedirs(os.path.join(directory, "testdata"), exist_ok=True)
        with open(os.path.join(directory, "config.yaml"), "w") as f:
            f.write(PROBLEM_CONFIG)
        with open(os.path.join(directory, "chk.cc"), "w") as f:
            f.write(checker_src)
        with open(os.path.join(self.tmp, "problems", "fixture", "testdata", "1.in")) as f:
            case_in = f.read()
        with open(os.path.join(self.tmp, "problems", "fixture", "testdata", "1.ans")) as f:
            case_ans = f.read()
        for case in ("1", "2"):
            with open(os.path.join(directory, "testdata", f"{case}.in"), "w") as f:
                f.write(case_in)
            with open(os.path.join(directory, "testdata", f"{case}.ans"), "w") as f:
                f.write(case_ans)
        return directory

    def test_timeout_scores_zero_and_returns(self):
        t0 = time.time()
        result = self.evaluate("slow")
        elapsed = time.time() - t0
        # 2 cases x (1s limit + 2s slack) plus compile time; must not hang
        self.assertLess(elapsed, 30)
        self.assertEqual(result.metrics["combined_score"], 0.0)
        self.assertEqual(result.metrics["valid"], 0.0)
        self.assertIn("timeout", result.artifacts.get("verdicts", ""))

    def test_case_subset_selection(self):
        result = self.evaluate("good", num_cases=1)
        self.assertEqual(result.metrics["num_cases_used"], 1.0)
        full = self.evaluate("good", full=True)
        self.assertEqual(full.metrics["num_cases_used"], 2.0)

    def test_select_cases_spreads_ids_not_first_n(self):
        select = self.evaluator._select_cases
        cases = [str(i) for i in range(1, 71)]  # problem-0 sized
        picked = select(cases, 12)
        # Assert exact IDs (not just the count) so a regression to first-N
        # selection cannot pass: the spread spans the whole ID range.
        self.assertEqual(
            picked,
            ["1", "7", "14", "20", "26", "32", "39", "45", "51", "57", "64", "70"],
        )
        self.assertEqual(picked[0], "1")
        self.assertEqual(picked[-1], "70")
        # And it is demonstrably not the first-N slice.
        self.assertNotEqual(picked, cases[:12])
        # Degenerate cases.
        self.assertEqual(select(cases, 1), ["1"])
        self.assertEqual(select(cases[:3], 5), cases[:3])

    def test_parse_memory(self):
        parse = self.evaluator._parse_memory
        self.assertEqual(parse("256m", 256.0), 256.0)
        self.assertEqual(parse("1g", 256.0), 1024.0)
        self.assertEqual(parse("512", 256.0), 512.0)
        self.assertEqual(parse("1k", 256.0), 1.0 / 1024)
        self.assertEqual(parse(None, 256.0), 256.0)
        self.assertEqual(parse("weird", 256.0), 256.0)

    def test_statement_exported_as_artifact(self):
        result = self.evaluate("good")
        self.assertIn("Sort the numbers", result.artifacts.get("statement", ""))

    def test_interactive_problem_rejected_with_artifact(self):
        inter_dir = os.path.join(self.tmp, "problems", "interactive")
        os.makedirs(inter_dir)
        with open(os.path.join(inter_dir, "config.yaml"), "w") as f:
            f.write("type: default\nchecker: interactor.cc\ntime: 1s\n")
        with open(os.path.join(inter_dir, "interactor.cc"), "w") as f:
            f.write("int main(){return 0;}\n")
        with open(os.path.join(inter_dir, "statement.txt"), "w") as f:
            f.write("interactive\n")
        testdata = os.path.join(inter_dir, "testdata")
        os.makedirs(testdata)
        with open(os.path.join(testdata, "1.in"), "w") as f:
            f.write("1\n")
        with open(os.path.join(testdata, "1.ans"), "w") as f:
            f.write("1\n")
        result = self.evaluator.evaluate(self.candidates["good"], problem_dir=inter_dir)
        self.assertEqual(result.metrics["combined_score"], 0.0)
        self.assertIn("not supported", result.artifacts.get("error", ""))

    def test_problem_dir_from_environment(self):
        os.environ["FCS_PROBLEM_DIR"] = self.problem_dir
        try:
            result = self.evaluator.evaluate(self.candidates["good"])
            self.assertEqual(result.metrics["combined_score"], 1.0)
        finally:
            del os.environ["FCS_PROBLEM_DIR"]


if __name__ == "__main__":
    unittest.main()
