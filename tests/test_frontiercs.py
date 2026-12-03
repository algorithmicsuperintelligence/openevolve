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
