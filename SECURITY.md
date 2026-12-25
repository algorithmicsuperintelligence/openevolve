# Security policy

Please do not report security vulnerabilities in public issues.

Instead, [report the vulnerability privately](https://github.com/algorithmicsuperintelligence/openevolve/security/advisories/new) through GitHub. Include the affected version, steps to reproduce, and the impact.

Fixes are made on `main` and included in the next release, so please check that the problem still exists in the latest version.

## Running OpenEvolve safely

OpenEvolve executes code: your evaluator, and every program the LLM generates, run as your user with your environment, including any API keys. Evaluation limits such as timeouts bound time, not access. When evolving code you do not trust, run OpenEvolve in a container or as a dedicated user without credentials it does not need.

The visualizer serves checkpoint data, including evolved code and prompts, and listens on `127.0.0.1` by default. Expose it on another address only on a network you trust.
