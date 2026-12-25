# OpenEvolve

<div align="center">

<img src="https://raw.githubusercontent.com/algorithmicsuperintelligence/openevolve/main/openevolve-logo.png" alt="OpenEvolve Logo" width="400">

**The most advanced open-source evolutionary coding agent**

*Turn your LLMs into autonomous code optimizers that discover breakthrough algorithms*

<p align="center">
  <a href="https://pypi.org/project/openevolve/"><img src="https://img.shields.io/pypi/v/openevolve" alt="PyPI version"></a>
  <a href="https://pepy.tech/projects/openevolve"><img src="https://static.pepy.tech/personalized-badge/openevolve?period=monthly&units=INTERNATIONAL_SYSTEM&left_color=GREY&right_color=GREEN&left_text=downloads%2Fmonth" alt="PyPI Downloads"></a>
  <a href="https://github.com/algorithmicsuperintelligence/openevolve/blob/main/LICENSE"><img src="https://img.shields.io/github/license/algorithmicsuperintelligence/openevolve" alt="License"></a>
</p>

[Quick Start](#quick-start) • [Used In Research](#used-in-research) • [Examples](#examples) • [Docs](#documentation) • [Discussions](https://github.com/algorithmicsuperintelligence/openevolve/discussions)

</div>

---

OpenEvolve is an open-source implementation of Google DeepMind's AlphaEvolve. It uses LLMs to mutate programs and evolves them with MAP-Elites and island populations, so you can point it at any problem you can score. It has become a standard tool and baseline for LLM-driven algorithm discovery: **cited in hundreds of research papers**, with 8,000+ GitHub stars, 1,250+ forks, 110+ contributors and 90,000+ monthly PyPI downloads.

## Used In Research

**Producing new results**

| Paper                                                                                                          | How OpenEvolve is used                                                   |
| -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| [New Bounds for Zarankiewicz Numbers via Reinforced LLM Evolutionary Search](https://arxiv.org/abs/2605.01120) | New bounds in extremal combinatorics, obtained with OpenEvolve           |
| [Let the Barbarians In: How AI Can Accelerate Systems Performance Research](https://arxiv.org/abs/2512.14806)  | Ten systems performance case studies, using OpenEvolve among other tools |
| [Algorithmic Algorithm Development with LLMs](https://arxiv.org/abs/2606.01975)                                | Contraction order optimization for tensor networks                       |
| [Even with AI, Bijection Discovery is Still Hard](https://arxiv.org/abs/2511.20987)                            | Combinatorial bijection discovery                                        |

**Security research**

| Paper                                                                                        | How OpenEvolve is used                                                     |
| -------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| [Trojan Hippo Bench](https://arxiv.org/abs/2605.01970)                                       | Adaptive red-teaming benchmark for persistent memory attacks on LLM agents |
| [Divide and Inject](https://arxiv.org/abs/2609.36576)                                        | Refining indirect prompt injection fragments                               |
| [LLM-Guided Prompt Evolution for Password Guessing](https://arxiv.org/abs/2604.12601)        | Evolving prompts that maximize cracking rate                               |
| [Targeted Black-Box Attacks on Perceptual Hash Algorithms](https://arxiv.org/abs/2607.11472) | Evolutionary attack framework based on GigaEvo and OpenEvolve              |

**Building on OpenEvolve**

| Paper                                                                                                                                                                                      | Relationship                                                                                                                |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| [Hill Sampling for Test-Time Scaling](https://arxiv.org/abs/2609.25510)                                                                                                                    | Builds on OpenEvolve's problems and evaluators                                                                              |
| [CodeEvolve: Runtime-Enriched Target Selection](https://arxiv.org/abs/2605.04677)                                                                                                          | Extends OpenEvolve for Java and Salesforce Apex                                                                             |
| [GraphIR](https://arxiv.org/abs/2608.01633)                                                                                                                                                | Neural architecture search states integrated into OpenEvolve                                                                |
| [SwarmEvolve: Latent Agent Swarms for Evolutionary Discovery and Optimization](https://arxiv.org/abs/2611.08483) · [Code](https://github.com/Qile-J/SwarmEvolve)                           | Uses OpenEvolve's problems and evaluators for 16 AlphaEvolve problems, and benchmarks against OpenEvolve                    |
| [Towards Feedback-to-Plan Decisions for Self-Evolving LLM Agents in CUDA Kernel Generation](https://openreview.net/forum?id=s70zO5Lvvj) · [Code](https://github.com/yuxuan-z19/cudanalyst) | Forks OpenEvolve as the evolution engine to attribute feedback signals to planning decisions in CUDA kernel self-evolution. |

New evolutionary agents also routinely benchmark against OpenEvolve, including [HarnessTTT](https://arxiv.org/abs/2610.17370), [FrugalEvo](https://arxiv.org/abs/2610.03675), [SEDIMA](https://arxiv.org/abs/2610.02361), [EvoDuet](https://arxiv.org/abs/2609.40340), [LoongFlow](https://arxiv.org/abs/2512.24077) and [AscendOptimizer](https://arxiv.org/abs/2603.23566).

Using OpenEvolve in your work? Open a pull request to add it here, and see [Citation](#citation).

## Results

| Domain               | Achievement                                                              | Example                                             |
| -------------------- | ------------------------------------------------------------------------ | --------------------------------------------------- |
| GPU optimization     | Hardware-optimized kernel discovery, with 2-3x speedups on real hardware | [MLX Metal Kernels](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/mlx_metal_kernel_opt/) |
| Mathematics          | State-of-the-art circle packing (n=26)                                   | [Circle Packing](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/circle_packing/)          |
| Algorithm design     | Adaptive sorting algorithms                                              | [Rust Adaptive Sort](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/rust_adaptive_sort/)  |
| Scientific computing | Automated filter design                                                  | [Signal Processing](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/signal_processing/)    |
| Multi-language       | Python, Rust, R, Metal shaders                                           | [All Examples](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/)                           |

| Generation 1                                             | Generation 190                                              | Generation 460 (final)                                   |
| -------------------------------------------------------- | ----------------------------------------------------------- | -------------------------------------------------------- |
| ![Initial](https://raw.githubusercontent.com/algorithmicsuperintelligence/openevolve/main/examples/circle_packing/circle_packing_1.png) | ![Progress](https://raw.githubusercontent.com/algorithmicsuperintelligence/openevolve/main/examples/circle_packing/circle_packing_190.png) | ![Final](https://raw.githubusercontent.com/algorithmicsuperintelligence/openevolve/main/examples/circle_packing/circle_packing_460.png) |
| Random placement                                         | Learning structure                                          | State-of-the-art result                                  |

**Compared with manual optimization:**

| Aspect              | Manual Optimization         | OpenEvolve                        |
| ------------------- | --------------------------- | --------------------------------- |
| Time to solution    | Days to weeks               | Hours                             |
| Exploration breadth | Limited by human creativity | LLM-proposed variants across diverse niches |
| Reproducibility     | Hard to replicate           | Seeded sampling and checkpoints   |
| Multi-objective     | Complex tradeoffs           | Multi-metric scoring, optional Pareto inspirations |
| Scaling             | Doesn't scale               | Parallel evolution across islands |

## Quick Start

Requires Python 3.10+ and access to an LLM.

```bash
git clone https://github.com/algorithmicsuperintelligence/openevolve.git
cd openevolve
pip install -e .

# The example uses Google Gemini by default (free tier available)
# Get your API key from: https://aistudio.google.com/apikey
export OPENAI_API_KEY="your-gemini-api-key"  # Yes, use OPENAI_API_KEY

python openevolve-run.py examples/function_minimization/initial_program.py \
  examples/function_minimization/evaluator.py \
  --config examples/function_minimization/config.yaml \
  --iterations 50
```

To use another provider, change `api_base` and the model in `config.yaml`. See [LLM Providers](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/llm-providers.md).

Or use it as a library (`pip install openevolve`):

```python
from openevolve import evolve_function

def bubble_sort(arr):
    for i in range(len(arr)):
        for j in range(len(arr) - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr

if __name__ == "__main__":
    result = evolve_function(
        bubble_sort,
        test_cases=[([3, 1, 2], [1, 2, 3]), ([5, 2, 8], [2, 5, 8])],
        iterations=50,
    )
    print(result.best_code)
```

`run_evolution` also takes inline code and an evaluator function. The `__main__` guard is required on macOS and Windows, and - since the evaluation process pool now uses the `spawn` start method everywhere - on Linux as well.

A Docker image is available too:

```bash
docker pull ghcr.io/algorithmicsuperintelligence/openevolve:latest

docker run --rm -v $(pwd):/app ghcr.io/algorithmicsuperintelligence/openevolve:latest \
  examples/function_minimization/initial_program.py \
  examples/function_minimization/evaluator.py --iterations 100
```

## How It Works

![OpenEvolve Architecture](https://raw.githubusercontent.com/algorithmicsuperintelligence/openevolve/main/openevolve-architecture.png)

- **Quality-diversity evolution:** MAP-Elites keeps diverse programs across feature dimensions.
- **Island populations:** separate populations with periodic migration prevent premature convergence.
- **LLM ensembles:** weighted combinations of models, from any OpenAI-compatible API or the Claude Code, GitHub Copilot and Codex CLIs.
- **Artifact feedback:** errors and evaluator output feed the next generation's prompt.
- **Reproducibility:** every component is seeded.

Mark the code to evolve with `EVOLVE-BLOCK-START` and `EVOLVE-BLOCK-END` comments. More in [How It Works](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/how-it-works.md).

Good fits are performance optimization, algorithm discovery, scientific computing, competitive programming and multi-objective problems.

| Your situation                                                | Is OpenEvolve a fit?                                                         |
| ------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| A program, and an evaluator that scores it automatically      | Yes, this is what it is built for                                            |
| You want many diverse candidates, not one answer              | Yes, MAP-Elites and islands keep a whole archive of different solutions      |
| Each candidate needs a person to judge it                     | Possible with manual mode, but slow: every LLM call waits for you            |
| A one-off bug fix or feature                                  | No, use a coding agent; OpenEvolve searches over many generated candidates   |

## Examples

| Project                                                          | Domain         | What it evolves                        |
| ---------------------------------------------------------------- | -------------- | -------------------------------------- |
| [Function Minimization](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/function_minimization/)         | Optimization   | Random search to simulated annealing   |
| [Circle Packing](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/circle_packing/)                       | Mathematics    | The n=26 AlphaEvolve task              |
| [AlphaEvolve Math Problems](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/alphaevolve_math_problems/) | Mathematics    | Problems from AlphaEvolve's appendices |
| [MLX GPU Kernels](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/mlx_metal_kernel_opt/)                | Hardware       | Apple Silicon Metal kernels            |
| [Rust Adaptive Sort](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/rust_adaptive_sort/)               | Algorithms     | Data-aware sorting                     |
| [Symbolic Regression](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/symbolic_regression/)             | Science        | Equation discovery on LLM-SRBench      |
| [Prompt Optimization](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/llm_prompt_optimization/)         | LLMs           | Prompts instead of code                |
| [Online Judge](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/online_judge_programming/)               | Programming    | Competitive programming solutions      |
| [Web Scraper + OptiLLM](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/web_scraper_optillm/)           | AI integration | Test-time compute                      |

Running Google's AlphaEvolve examples? See the [interoperability walkthrough](https://github.com/algorithmicsuperintelligence/openevolve/tree/main/examples/alphaevolve_interop/).

## Documentation

- [How It Works](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/how-it-works.md): the evolution pipeline and its features
- [LLM Providers](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/llm-providers.md): provider setup and cost
- [Configuration](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/configuration.md): options, evaluator arguments, prompt templates, island and population strategies, artifacts, and the visualizer
- [Run-level token budget](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/configuration.md#run-level-token-budget) explains how to limit reported usage across checkpoints with `max_total_tokens`.
- [System Messages](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/system-messages.md): the guidance that matters most for good results
- [Showcase](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/showcase.md): worked before-and-after examples
- [FAQ](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/faq.md) and [Roadmap](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/roadmap.md)

Articles:

- [Towards Open Evolutionary Agents](https://huggingface.co/blog/driaforall/towards-open-evolutionary-agents)
- [OpenEvolve: GPU Kernel Discovery](https://huggingface.co/blog/codelion/openevolve-gpu-kernel-discovery)
- [OpenEvolve: Evolutionary Coding with LLMs](https://huggingface.co/blog/codelion/openevolve)

## Contributing

Contributions are welcome. See the [Contributing Guide](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/CONTRIBUTING.md) and [`good first issue`](https://github.com/algorithmicsuperintelligence/openevolve/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) labels.

<a href="https://github.com/algorithmicsuperintelligence/openevolve/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=algorithmicsuperintelligence/openevolve" />
</a>

## Citation

If you use OpenEvolve in your research, please cite the software below. GitHub's **Cite this repository** button gives the same entry in APA and BibTeX, from [`CITATION.cff`](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/CITATION.cff).

```bibtex
@software{openevolve,
  title = {OpenEvolve: an open-source evolutionary coding agent},
  author = {Asankhaya Sharma},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/algorithmicsuperintelligence/openevolve}
}
```

If your work builds on the AlphaEvolve method itself, please also cite the AlphaEvolve paper: Novikov et al., [*AlphaEvolve: A coding agent for scientific and algorithmic discovery*](https://arxiv.org/abs/2506.13131), 2025.
