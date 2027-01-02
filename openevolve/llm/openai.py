"""
OpenAI API interface for LLMs

This module also supports a "manual mode" (human-in-the-loop) where prompts are written
to a task queue directory and the system waits for a corresponding *.answer.json file
"""

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlparse

import openai

from openevolve.llm.base import LLMInterface

logger = logging.getLogger(__name__)


def _iso_now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _build_display_prompt(messages: List[Dict[str, str]]) -> str:
    """
    Render messages into a single plain-text prompt for the manual UI.
    """
    chunks: List[str] = []
    for m in messages:
        role = str(m.get("role", "user")).upper()
        content = m.get("content", "")
        chunks.append(f"### {role}\n{content}\n")
    return "\n".join(chunks).rstrip() + "\n"


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _server_retry_delay(error: Exception) -> Optional[float]:
    """Seconds the server asked to wait before the next attempt, or None if it didn't say."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        if headers.get("retry-after-ms"):
            return float(headers["retry-after-ms"]) / 1000
        value = headers.get("retry-after")
        if value:
            try:
                return float(value)
            except ValueError:
                return parsedate_to_datetime(value).timestamp() - time.time()

        # Gemini has no header. It sends a google.rpc.RetryInfo in the error, and its
        # OpenAI-compatible endpoint puts the error in a list.
        body = getattr(error, "body", None)
        if isinstance(body, list):
            body = body[0] if body else None
        if isinstance(body, dict):
            body = body.get("error", body)
            for detail in body.get("details") or []:
                if str(detail.get("@type", "")).endswith("google.rpc.RetryInfo"):
                    return float(detail["retryDelay"].removesuffix("s"))
    except (AttributeError, KeyError, TypeError, ValueError):
        pass  # Not in a format we know
    return None


class OpenAILLM(LLMInterface):
    """LLM interface using OpenAI-compatible APIs"""

    def __init__(
        self,
        model_cfg: Optional[dict] = None,
    ):
        self.model = model_cfg.name
        self.system_message = model_cfg.system_message
        self.temperature = model_cfg.temperature
        self.top_p = model_cfg.top_p
        self.max_tokens = model_cfg.max_tokens
        self.timeout = model_cfg.timeout
        self.retries = model_cfg.retries
        self.retry_delay = model_cfg.retry_delay
        self.api_base = model_cfg.api_base
        self.api_key = model_cfg.api_key
        configured_api_type = getattr(model_cfg, "api_type", None)
        self.api_type = (
            configured_api_type
            if isinstance(configured_api_type, str) and configured_api_type
            else "chat_completions"
        )
        if self.api_type not in {"chat_completions", "responses"}:
            raise ValueError("api_type must be 'chat_completions' or 'responses'")
        self.random_seed = getattr(model_cfg, "random_seed", None)
        self.reasoning_effort = getattr(model_cfg, "reasoning_effort", None)
        self.last_usage: Optional[Dict[str, Any]] = None
        self._seed_skip_logged = False
        self._responses_seed_skip_logged = False

        # Manual mode: enabled via llm.manual_mode in config.yaml
        self.manual_mode = getattr(model_cfg, "manual_mode", False) is True
        self.manual_queue_dir: Optional[Path] = None

        if self.manual_mode:
            qdir = getattr(model_cfg, "_manual_queue_dir", None)
            if not qdir:
                raise ValueError(
                    "Manual mode is enabled but manual_queue_dir is missing. "
                    "This should be injected by the OpenEvolve controller."
                )
            self.manual_queue_dir = Path(str(qdir)).expanduser().resolve()
            self.manual_queue_dir.mkdir(parents=True, exist_ok=True)
            self.client = None
        else:
            # Set up API client (normal mode)
            # generate_with_context retries on its own, honouring retries and
            # retry_delay; SDK retries underneath would multiply the attempts
            self.client = openai.AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.api_base,
                timeout=self.timeout,
                max_retries=0,
            )

        # Only log unique models to reduce duplication
        if not hasattr(logger, "_initialized_models"):
            logger._initialized_models = set()

        if self.model not in logger._initialized_models:
            logger.info(f"Initialized OpenAI LLM with model: {self.model}")
            logger._initialized_models.add(self.model)

    async def generate(self, prompt: str, **kwargs) -> str:
        """Generate text from a prompt"""
        return await self.generate_with_context(
            system_message=self.system_message,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )

    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:
        """Generate text using a system message and conversational context"""
        # Prepare messages with system message
        formatted_messages = [{"role": "system", "content": system_message}]
        formatted_messages.extend(messages)

        # Set up generation parameters
        # Define OpenAI reasoning models that require max_completion_tokens
        # These models don't support temperature/top_p and use different parameters
        OPENAI_REASONING_MODEL_PREFIXES = (
            # O-series reasoning models
            "o1-",
            "o1",  # o1, o1-mini, o1-preview
            "o3-",
            "o3",  # o3, o3-mini, o3-pro
            "o4-",  # o4-mini
            # GPT-5 series are also reasoning models
            "gpt-5-",
            "gpt-5",  # gpt-5, gpt-5-mini, gpt-5-nano
            # The GPT OSS series are also reasoning models
            "gpt-oss-120b",
            "gpt-oss-20b",
        )

        # Check if this is an OpenAI reasoning model based on model name pattern
        # This works for all endpoints (OpenAI, Azure, OptiLLM, OpenRouter, etc.)
        # Compare the bare model name so provider-prefixed IDs such as
        # "openai/o3-mini" (OpenRouter, LiteLLM) are detected too
        model_lower = str(self.model).lower().rsplit("/", 1)[-1]
        is_openai_reasoning_model = model_lower.startswith(OPENAI_REASONING_MODEL_PREFIXES)

        if is_openai_reasoning_model:
            # For OpenAI reasoning models
            params = {
                "model": self.model,
                "messages": formatted_messages,
                "max_completion_tokens": kwargs.get("max_tokens", self.max_tokens),
            }
            # Add optional reasoning parameters if provided
            reasoning_effort = kwargs.get("reasoning_effort", self.reasoning_effort)
            if reasoning_effort is not None:
                params["reasoning_effort"] = reasoning_effort
            if "verbosity" in kwargs:
                params["verbosity"] = kwargs["verbosity"]
        else:
            # Standard parameters for all other models
            params = {
                "model": self.model,
                "messages": formatted_messages,
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            }
            temperature = kwargs.get("temperature", self.temperature)
            if temperature is not None:
                params["temperature"] = temperature
            top_p = kwargs.get("top_p", self.top_p)
            if top_p is not None:
                params["top_p"] = top_p

            # Handle reasoning_effort for open source reasoning models.
            reasoning_effort = kwargs.get("reasoning_effort", self.reasoning_effort)
            if reasoning_effort is not None:
                params["reasoning_effort"] = reasoning_effort

        # Add seed parameter for reproducibility if configured
        # Skip seed parameter for Google AI Studio endpoint as it doesn't support it
        # Seed only makes sense for actual API calls
        seed = kwargs.get("seed", self.random_seed)
        if seed is not None and not self.manual_mode:
            if urlparse(self.api_base or "").hostname == "generativelanguage.googleapis.com":
                if not self._seed_skip_logged:
                    logger.warning(
                        "Skipping seed parameter as Google AI Studio endpoint doesn't support it. "
                        "Reproducibility may be limited."
                    )
                    self._seed_skip_logged = True
            elif urlparse(self.api_base or "").hostname == "api.mistral.ai":
                params["extra_body"] = {"random_seed": seed}
            else:
                params["seed"] = seed

        # Attempt the API call with retries
        retries = kwargs.get("retries", self.retries)
        retry_delay = kwargs.get("retry_delay", self.retry_delay)

        # Manual mode: no timeout unless explicitly passed by the caller
        if self.manual_mode:
            timeout = kwargs.get("timeout", None)
            return await self._manual_wait_for_answer(params, timeout=timeout)

        timeout = kwargs.get("timeout", self.timeout)

        for attempt in range(retries + 1):
            attempt_start = time.monotonic()
            try:
                response = await asyncio.wait_for(self._call_api(params), timeout=timeout)
                return response
            except asyncio.TimeoutError:
                if attempt < retries:
                    logger.warning(f"Timeout on attempt {attempt + 1}/{retries + 1}. Retrying...")
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error(f"All {retries + 1} attempts failed with timeout")
                    raise
            except Exception as e:
                if attempt < retries:
                    # A rate limit usually outlasts retry_delay. Wait as long as the server
                    # asks, within the time this attempt may take in total: the watchdog in
                    # process_parallel allows timeout + retry_delay for each attempt.
                    delay = retry_delay
                    requested = _server_retry_delay(e)
                    if requested is not None and requested > retry_delay:
                        left = (timeout or 0) + retry_delay - (time.monotonic() - attempt_start)
                        if requested <= left:
                            delay = requested
                    logger.warning(
                        f"Error on attempt {attempt + 1}/{retries + 1}: {str(e)}. "
                        f"Retrying in {delay:g}s..."
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error(f"All {retries + 1} attempts failed with error: {str(e)}")
                    raise

    async def _call_api(self, params: Dict[str, Any]) -> str:
        """Make the actual API call"""
        if self.client is None:
            raise RuntimeError("OpenAI client is not initialized (manual_mode enabled?)")
        if self.api_type == "responses":
            return await self._call_responses_api(params)

        # Await the async client directly instead of running a blocking
        # sync client in the default thread-pool executor, which can
        # deadlock when the executor is saturated (see issue #278)
        response = await self.client.chat.completions.create(**params, stream=False)
        if isinstance(response, str):
            # Some endpoints stream Server-Sent Events even when asked not to
            raise ValueError(
                "LLM endpoint returned a raw string instead of a chat completion "
                f"(streaming responses are not supported): {response[:200]!r}"
            )
        # Logging of system prompt, user message and response content
        logger = logging.getLogger(__name__)
        logger.debug(f"API parameters: {params}")
        logger.debug(f"API response: {response.choices[0].message.content}")

        finish_reason = getattr(response.choices[0], "finish_reason", None)
        if finish_reason == "length":
            limit = params.get("max_completion_tokens") or params.get("max_tokens")
            logger.warning(
                f"Response from {self.model} was cut off at the token limit "
                f"(finish_reason=length, max_tokens={limit}). Thinking models count "
                "reasoning tokens toward this limit; raise llm.max_tokens."
            )

        usage = getattr(response, "usage", None)
        if usage is not None:
            prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            completion_tokens = getattr(usage, "completion_tokens", 0) or 0
            total_tokens = getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)
            self.last_usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "model": str(self.model),
                "finish_reason": finish_reason,
            }
            logger.info(
                f"LLM Token Usage ({self.model}): "
                f"prompt_tokens={prompt_tokens}, "
                f"completion_tokens={completion_tokens}, "
                f"total_tokens={total_tokens}"
            )
        else:
            self.last_usage = None
            logger.info(f"LLM Token Usage ({self.model}): usage info not returned by API")

        content = response.choices[0].message.content
        # Mistral's API reasoning models return content as a list of typed
        # chunks (thinking + text); keep only the text chunks
        if isinstance(content, list):
            content = "".join(chunk["text"] for chunk in content if chunk.get("type") == "text")
            if not content:
                raise ValueError("API returned no text content in response chunks")
        if content is None:
            # Null content has several causes: a thinking model can spend
            # the entire completion budget on reasoning, but filters and
            # endpoint quirks can also return no text. Report the facts and
            # give budget advice only when the evidence supports it.
            usage = getattr(response, "usage", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
            limit = params.get("max_completion_tokens") or params.get("max_tokens")
            facts = (
                f"{self.model} returned no content (content=None, "
                f"completion_tokens={completion_tokens}, max_tokens={limit}, "
                f"finish_reason={finish_reason})"
            )
            budget_exhausted = finish_reason == "length" or (
                completion_tokens is not None and limit is not None and completion_tokens >= limit
            )
            if budget_exhausted:
                logger.warning(
                    f"{facts}; the completion budget was exhausted before any text was "
                    "produced (often reasoning tokens on thinking models). Raise "
                    "llm.max_tokens or lower the model's reasoning effort."
                )
            else:
                logger.warning(f"{facts}; the endpoint produced no text for this request.")
        return content

    def _build_responses_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        messages = params.get("messages", [])
        instructions = [
            message.get("content", "") for message in messages if message.get("role") == "system"
        ]
        response_params: Dict[str, Any] = {
            "model": params["model"],
            "input": [message for message in messages if message.get("role") != "system"],
        }
        if instructions:
            response_params["instructions"] = "\n\n".join(instructions)

        max_output_tokens = params.get("max_completion_tokens") or params.get("max_tokens")
        if max_output_tokens is not None:
            response_params["max_output_tokens"] = max_output_tokens
        for key in ("temperature", "top_p"):
            if params.get(key) is not None:
                response_params[key] = params[key]
        if params.get("reasoning_effort") is not None:
            response_params["reasoning"] = {"effort": params["reasoning_effort"]}
        if params.get("verbosity") is not None:
            response_params["text"] = {"verbosity": params["verbosity"]}

        has_seed = "seed" in params or "random_seed" in params.get("extra_body", {})
        if has_seed and not self._responses_seed_skip_logged:
            logger.warning(
                "OpenAI Responses API does not support seed; skipping it. "
                "Reproducibility may be limited."
            )
            self._responses_seed_skip_logged = True
        return response_params

    async def _call_responses_api(self, params: Dict[str, Any]) -> str:
        responses_client = getattr(self.client, "responses", None)
        if responses_client is None:
            raise RuntimeError(
                "Responses API requires an OpenAI SDK with client.responses support; "
                "upgrade the 'openai' package."
            )
        response_params = self._build_responses_params(params)
        response = await responses_client.create(**response_params, stream=False)
        if isinstance(response, str):
            raise ValueError(
                "LLM endpoint returned a raw string instead of a Responses API object "
                f"(streaming responses are not supported): {response[:200]!r}"
            )

        content = getattr(response, "output_text", "") or ""
        status = getattr(response, "status", None)
        incomplete_details = getattr(response, "incomplete_details", None)
        incomplete_reason = getattr(incomplete_details, "reason", None)
        reached_output_limit = status == "incomplete" and incomplete_reason == "max_output_tokens"
        finish_reason = "stop" if status in (None, "completed") else str(status)
        if reached_output_limit:
            finish_reason = "length"

        logger.debug(f"API parameters: {response_params}")
        logger.debug(f"API response: {content}")
        if finish_reason == "length":
            logger.warning(
                f"Response from {self.model} was cut off at the token limit "
                f"(finish_reason=length, max_output_tokens={response_params.get('max_output_tokens')}). "
                "Thinking models count reasoning tokens toward this limit; raise llm.max_tokens."
            )

        usage = getattr(response, "usage", None)
        if usage is not None:
            prompt_tokens = getattr(usage, "input_tokens", 0) or 0
            completion_tokens = getattr(usage, "output_tokens", 0) or 0
            total_tokens = getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)
            self.last_usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "model": str(self.model),
                "finish_reason": finish_reason,
            }
            logger.info(
                f"LLM Token Usage ({self.model}): "
                f"prompt_tokens={prompt_tokens}, "
                f"completion_tokens={completion_tokens}, "
                f"total_tokens={total_tokens}"
            )
        else:
            self.last_usage = None
            logger.info(f"LLM Token Usage ({self.model}): usage info not returned by API")

        if status not in (None, "completed") and not reached_output_limit:
            raise ValueError(f"Responses API did not complete generation (status={status})")
        if not content:
            raise ValueError("Responses API returned no text content")
        return content

    async def _manual_wait_for_answer(
        self, params: Dict[str, Any], timeout: Optional[Union[int, float]]
    ) -> str:
        """
        Manual mode: write a task JSON file and poll for *.answer.json
        If timeout is provided, we respect it; otherwise we wait indefinitely
        """

        if self.manual_queue_dir is None:
            raise RuntimeError("manual_queue_dir is not initialized")

        task_id = str(uuid.uuid4())
        messages = params.get("messages", [])
        display_prompt = _build_display_prompt(messages)

        task_payload: Dict[str, Any] = {
            "id": task_id,
            "created_at": _iso_now(),
            "model": params.get("model"),
            "display_prompt": display_prompt,
            "messages": messages,
            "meta": {
                "max_tokens": params.get("max_tokens"),
                "max_completion_tokens": params.get("max_completion_tokens"),
                "temperature": params.get("temperature"),
                "top_p": params.get("top_p"),
                "reasoning_effort": params.get("reasoning_effort"),
                "verbosity": params.get("verbosity"),
            },
        }

        task_path = self.manual_queue_dir / f"{task_id}.json"
        answer_path = self.manual_queue_dir / f"{task_id}.answer.json"

        _atomic_write_json(task_path, task_payload)
        logger.info(f"[manual_mode] Task enqueued: {task_path}")

        start = time.time()
        poll_interval = 0.5

        while True:
            if answer_path.exists():
                try:
                    data = json.loads(answer_path.read_text(encoding="utf-8"))
                except Exception as e:
                    logger.warning(f"[manual_mode] Failed to parse answer JSON for {task_id}: {e}")
                    await asyncio.sleep(poll_interval)
                    continue

                answer = str(data.get("answer") or "")
                logger.info(f"[manual_mode] Answer received for {task_id}")
                return answer

            if timeout is not None and (time.time() - start) > float(timeout):
                raise asyncio.TimeoutError(
                    f"Manual mode timed out after {timeout} seconds waiting for answer of task {task_id}"
                )

            await asyncio.sleep(poll_interval)
