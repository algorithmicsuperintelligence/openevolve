"""
LLM module initialization
"""

from openevolve.llm.bandit import BanditEnsembleScheduler, compute_bandit_reward
from openevolve.llm.base import LLMInterface
from openevolve.llm.claude_code import ClaudeCodeLLM, init_claude_code_client
from openevolve.llm.codex_app_server import CodexAppServerLLM, init_codex_app_server_client
from openevolve.llm.copilot_cli import CopilotCLILLM, init_copilot_cli_client
from openevolve.llm.ensemble import LLMEnsemble
from openevolve.llm.openai import OpenAILLM

__all__ = [
    "LLMInterface",
    "OpenAILLM",
    "ClaudeCodeLLM",
    "init_claude_code_client",
    "CopilotCLILLM",
    "init_copilot_cli_client",
    "CodexAppServerLLM",
    "init_codex_app_server_client",
    "LLMEnsemble",
    "BanditEnsembleScheduler",
    "compute_bandit_reward",
]
