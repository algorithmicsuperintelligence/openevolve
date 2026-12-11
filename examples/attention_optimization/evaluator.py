#!/usr/bin/env python3
"""
Improved MLIR Evaluator with Better Simulation
Since real execution is failing, this uses sophisticated IR analysis for performance estimation.
"""

import random
import subprocess
import tempfile
import time
import os
import shutil
from pathlib import Path
import json
import traceback
import re


class MLIRAttentionEvaluator:
    def __init__(self):
        self.verify_tools()
        self.mlir_file = Path("mlir/self_attn_with_consts_linalg_dialect.mlir")
        # self.mlir_file = Path("mlir/export_mlir.mlir")
        self.baseline_mlir = None
        self.baseline_metrics = None

    def verify_tools(self):
        """Verify MLIR tools are available"""
        tools = ["mlir-opt"]
        for tool in tools:
            if not shutil.which(tool):
                raise RuntimeError(f"Required tool not found: {tool}")
        print("MLIR tools verified: mlir-opt")

    def load_baseline_mlir(self):
        """Load baseline MLIR from file"""
        if self.mlir_file.exists():
            with open(self.mlir_file, "r") as f:
                content = f.read()
            print(f"Loaded baseline MLIR: {len(content)} characters")
            return content
        else:
            raise FileNotFoundError(f"MLIR file not found: {self.mlir_file}")

    def analyze_ir_complexity(self, mlir_content):
        """Analyze MLIR IR for performance-relevant characteristics"""
        lines = mlir_content.splitlines()

        metrics = {
            "total_lines": len(lines),
            "total_chars": len(mlir_content),
            "operations": 0,
            "loops": 0,
            "memory_ops": 0,
            "arithmetic_ops": 0,
            "linalg_ops": 0,
            "func_calls": 0,
            "nested_depth": 0,
        }

        current_depth = 0
        max_depth = 0

        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("//"):
                continue

            # Count braces for nesting depth
            current_depth += stripped.count("{") - stripped.count("}")
            max_depth = max(max_depth, current_depth)

            # Count different operation types
            if "=" in stripped and ("%" in stripped or "@" in stripped):
                metrics["operations"] += 1

            # Specific operation patterns
            if any(loop_kw in stripped for loop_kw in ["scf.for", "affine.for", "scf.while"]):
                metrics["loops"] += 1

            if any(
                mem_op in stripped
                for mem_op in ["memref.load", "memref.store", "tensor.extract", "tensor.insert"]
            ):
                metrics["memory_ops"] += 1

            if any(
                arith_op in stripped
                for arith_op in ["arith.addf", "arith.mulf", "arith.divf", "arith.subf"]
            ):
                metrics["arithmetic_ops"] += 1

            if "linalg." in stripped:
                metrics["linalg_ops"] += 1

            if "func.call" in stripped or "call @" in stripped:
                metrics["func_calls"] += 1

        metrics["nested_depth"] = max_depth
        return metrics

    def estimate_performance_from_ir(self, optimized_metrics, baseline_metrics, params):
        """Estimate performance based on IR analysis"""

        # Calculate relative changes
        ops_ratio = optimized_metrics["operations"] / max(baseline_metrics["operations"], 1)
        size_ratio = optimized_metrics["total_chars"] / max(baseline_metrics["total_chars"], 1)
        loop_ratio = optimized_metrics["loops"] / max(baseline_metrics["loops"], 1)
        arith_ratio = optimized_metrics["arithmetic_ops"] / max(
            baseline_metrics["arithmetic_ops"], 1
        )

        # Base performance model
        base_speedup = 1.0

        # Size reduction usually means optimization
        if size_ratio < 1.0:
            base_speedup += (1.0 - size_ratio) * 0.5  # Up to 50% speedup from size reduction

        # Loop optimizations
        unroll_factor = params.get("unroll_factor", 1)
        if unroll_factor > 1:
            base_speedup += min(unroll_factor * 0.05, 0.3)  # Up to 30% from unrolling

        # Memory optimizations
        if params.get("use_shared_memory", False):
            base_speedup += 0.15  # 15% from better memory usage

        # Loop interchange
        if params.get("loop_interchange", False):
            base_speedup += 0.10  # 10% from better cache locality

        # Penalize if optimization increased complexity significantly
        if ops_ratio > 1.2:
            base_speedup *= 0.9  # 10% penalty for increased complexity

        # Add some realistic noise
        import random

        noise = random.Random(42).uniform(
            0.95, 1.05
        )  # seeded per call: identical inputs score identically
        final_speedup = base_speedup * noise

        # Estimate runtime (inverse of speedup)
        base_runtime = 10.0  # Baseline runtime in arbitrary units
        estimated_runtime = base_runtime / final_speedup

        return {
            "speedup": final_speedup,
            "runtime": estimated_runtime,
            "method": "ir_analysis",
            "size_ratio": size_ratio,
            "ops_ratio": ops_ratio,
            "optimization_score": base_speedup,
        }

    def apply_optimizations(self, mlir_content, params):
        """Apply MLIR optimization passes based on parameters"""
        print(f"Applying optimizations: {params}")

        # Build pass pipeline with only verified working passes
        passes = ["canonicalize", "cse", "linalg-fold-unit-extent-dims"]

        # Add unroll with parameter
        unroll_factor = params.get("unroll_factor", 1)
        if unroll_factor > 1:
            passes.append(f"func.func(affine-loop-unroll)")

        # Add conditional passes
        if params.get("use_shared_memory", False):
            passes.append("linalg-fold-unit-extent-dims")

        if params.get("loop_interchange", False):
            passes.append("canonicalize")

        passes.extend(["canonicalize", "cse"])

        pipeline = f"builtin.module({','.join(passes)})"
        print(f"Using pipeline: {pipeline}")

        # Write the IR to a file, close it, then run mlir-opt: on Windows an
        # open handle blocks deletion, so the file must be closed before the
        # unlink in the finally block (issue #633).
        with tempfile.NamedTemporaryFile(mode="w", suffix=".mlir", delete=False) as input_file:
            input_file.write(mlir_content)
            input_file_path = input_file.name

        try:
            try:
                start_time = time.time()
                cmd = ["mlir-opt", input_file_path, f"--pass-pipeline={pipeline}"]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                compile_time = time.time() - start_time

                if result.returncode != 0:
                    return None, f"Optimization failed: {result.stderr}", None

                print(f"Optimization succeeded (compile time: {compile_time:.3f}s)")
                return result.stdout, None, compile_time

            except subprocess.TimeoutExpired:
                return None, "Optimization timeout", None
            except Exception as e:
                return None, f"Optimization error: {str(e)}", None
        finally:
            os.unlink(input_file_path)

    def evaluate(self, optimize_attention_input):
        """Main evaluation function called by OpenEvolve"""
        try:
            # Handle different input types from OpenEvolve
            if isinstance(optimize_attention_input, str):
                # OpenEvolve writes candidates via tempfile.NamedTemporaryFile,
                # which resolves to /var/folders/... on macOS and %TEMP%\...
                # on Windows - accept an existing .py file wherever the
                # platform's tempdir lives (issue #633).
                if os.path.isfile(optimize_attention_input) and optimize_attention_input.endswith(
                    ".py"
                ):
                    print(f"Loading code from: {optimize_attention_input}")
                    # Load the candidate as a module (the framework writes
                    # UTF-8, so this reads identically on every platform
                    # default encoding). exec()-ing the source text directly
                    # trips SAST code-injection checks (CWE-94).
                    import importlib.util
                    import sys
                    import uuid

                    spec = importlib.util.spec_from_file_location(
                        f"attention_candidate_{uuid.uuid4().hex}", optimize_attention_input
                    )
                    if spec is None or spec.loader is None:
                        raise ValueError(
                            f"Cannot load candidate module: {optimize_attention_input}"
                        )
                    module = importlib.util.module_from_spec(spec)
                    # Register before exec_module: standard decorators such as
                    # @dataclass look up the class's module in sys.modules,
                    # which module_from_spec alone leaves empty.
                    sys.modules[spec.name] = module
                    try:
                        spec.loader.exec_module(module)

                        optimize_attention_func = getattr(module, "optimize_attention", None)
                        if optimize_attention_func is not None:
                            print("Calling loaded optimize_attention function...")
                            params = optimize_attention_func()
                        else:
                            raise ValueError("No optimize_attention function found in loaded code")
                    finally:
                        sys.modules.pop(spec.name, None)
                else:
                    raise ValueError(
                        f"Expected an existing .py file path, got: {optimize_attention_input}"
                    )

            elif callable(optimize_attention_input):
                print("Calling optimize_attention function...")
                params = optimize_attention_input()
            elif isinstance(optimize_attention_input, dict):
                print("Using direct parameters...")
                params = optimize_attention_input
            else:
                raise ValueError(f"Unexpected input type: {type(optimize_attention_input)}")

            print(f"Evaluating parameters: {params}")

            # Load baseline MLIR
            if self.baseline_mlir is None:
                self.baseline_mlir = self.load_baseline_mlir()
                self.baseline_metrics = self.analyze_ir_complexity(self.baseline_mlir)
                print(
                    f"Baseline metrics: {self.baseline_metrics['operations']} ops, {self.baseline_metrics['loops']} loops"
                )

            # Apply optimizations
            optimized_mlir, error, compile_time = self.apply_optimizations(
                self.baseline_mlir, params
            )
            if error:
                print(f"Compilation failed: {error}")
                # combined_score: 0.0 keeps failed candidates below every
                # working optimization; the string error marks the
                # evaluation as failed (metrics_utils.is_failed_evaluation)
                # without leaking a large numeric penalty into fitness.
                return {
                    "combined_score": 0.0,
                    "error": f"compilation failed: {error}",
                }

            # Analyze optimized IR
            print(optimized_mlir)
            optimized_metrics = self.analyze_ir_complexity(optimized_mlir)
            print(
                f"Optimized metrics: {optimized_metrics['operations']} ops, {optimized_metrics['loops']} loops"
            )

            # Estimate performance using IR analysis
            print("Using sophisticated IR analysis for performance estimation...")
            result = self.estimate_performance_from_ir(
                optimized_metrics, self.baseline_metrics, params
            )

            # Target-miss distance (diagnostic only, lower is better).
            # This must NOT be reported as "error": OpenEvolve treats any
            # nonzero numeric "error" as a failed evaluation (#629), and a
            # miss-distance averaged into fitness inverts the objective.
            speedup = result.get("speedup", 0.0)
            runtime = result.get("runtime", 1.0)
            target_speedup = params.get("target_speedup", 1.32)
            target_miss = max(0.0, target_speedup - speedup)
            if speedup >= target_speedup:
                print(f"TARGET ACHIEVED! {speedup:.3f}x >= {target_speedup}x")
            else:
                print(f"Target missed: {speedup:.3f}x < {target_speedup}x")

            result_data = {
                # Explicit fitness: OpenEvolve maximizes combined_score,
                # and speedup is the objective (higher is better). Without
                # this, the lower-is-better miss distance and the
                # higher-is-better speedup get averaged into one score.
                "combined_score": float(speedup),
                "speedup": float(speedup),
                "target_miss": float(target_miss),
                "runtime": float(runtime),
                "compile_time": float(compile_time or 0),
                "method": result.get("method", "ir_analysis"),
                "size_ratio": result.get("size_ratio", 1.0),
                "optimization_score": result.get("optimization_score", 1.0),
            }

            print(
                f"📊 Result: speedup={speedup:.3f}x "
                f"(target_miss={target_miss:.3f}), runtime={runtime:.3f}"
            )
            return result_data

        except Exception as e:
            error_msg = str(e)
            print(f"Evaluation exception: {error_msg}")
            print(f"Exception type: {type(e).__name__}")
            print(f"Traceback: {traceback.format_exc()}")
            # 0.0 fitness + string error: a crashed candidate must never
            # outrank a working optimization (issue #633), and the string
            # error marks the evaluation as failed without a numeric
            # penalty leaking into fitness.
            return {
                "combined_score": 0.0,
                "error": f"{type(e).__name__}: {error_msg}",
            }


# Create global evaluator instance
evaluator = MLIRAttentionEvaluator()


def evaluate(optimize_attention):
    """Entry point for OpenEvolve"""
    return evaluator.evaluate(optimize_attention)


if __name__ == "__main__":
    print("Testing Improved MLIR Evaluator...")

    def test_params():
        return {
            "tile_size_m": 32,
            "tile_size_n": 64,
            "unroll_factor": 4,
            "use_shared_memory": True,
            "loop_interchange": True,
            "target_speedup": 1.32,
        }

    result = evaluate(test_params)
    print(f"Test result: {json.dumps(result, indent=2)}")
