"""OpenAI-compatible Qwen chat backend for optimizer and target paths."""
from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from skillopt.model.common import (
    CompatAssistantMessage,
    CompatToolCall,
    CompatToolFunction,
    TokenTracker,
    default_model_for_backend,
)


@dataclass
class QwenChatConfig:
    base_url: str
    api_key: str
    timeout_seconds: float
    max_tokens: int
    temperature: float | None
    enable_thinking: bool
    deployment: str


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _parse_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    raw = str(value).strip()



    if raw.lower() in {"", "none", "null", "default"}:
        return None
    return float(raw)


def _parse_int(value: Any, default: int) -> int:
    if value is None:
        return default
    raw = str(value).strip()
    return int(raw) if raw else default


def _role_env(role: str, key: str, default: str) -> str:
    role_key = f"{role.upper()}_QWEN_CHAT_{key}"
    generic_key = f"QWEN_CHAT_{key}"
    return os.environ.get(role_key) or os.environ.get(generic_key) or default


def _initial_config(role: str) -> QwenChatConfig:
    role_upper = role.upper()
    deployment_env = "OPTIMIZER_DEPLOYMENT" if role == "optimizer" else "TARGET_DEPLOYMENT"
    return QwenChatConfig(
        base_url=_role_env(role, "BASE_URL", "http://localhost:8000/v1"),
        api_key=_role_env(role, "API_KEY", ""),
        timeout_seconds=float(_role_env(role, "TIMEOUT_SECONDS", "300") or 300),
        max_tokens=_parse_int(_role_env(role, "MAX_TOKENS", "8000"), 8000),
        temperature=_parse_optional_float(_role_env(role, "TEMPERATURE", "0.7")),
        enable_thinking=_parse_bool(_role_env(role, "ENABLE_THINKING", "false")),
        deployment=(
            os.environ.get(f"{role_upper}_QWEN_CHAT_MODEL")
            or os.environ.get("QWEN_CHAT_MODEL")
            or os.environ.get(deployment_env)
            or default_model_for_backend("qwen_chat")
        ),
    )


OPTIMIZER_CONFIG = _initial_config("optimizer")
TARGET_CONFIG = _initial_config("target")

_config_lock = threading.Lock()
tracker = TokenTracker()


def _chat_url(config: QwenChatConfig) -> str:
    base = config.base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return model_dump(mode="json")
        except TypeError:
            return model_dump()
    return str(value)


def _usage_from_payload(payload: dict[str, Any]) -> dict[str, int]:
    usage = payload.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _compat_message_from_payload(message: dict[str, Any], choice: dict[str, Any]) -> CompatAssistantMessage:
    content = message.get("content") or ""
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    tool_calls: list[CompatToolCall] = []
    for index, tool_call in enumerate(message.get("tool_calls") or [], start=1):
        function = tool_call.get("function") or {}
        tool_calls.append(
            CompatToolCall(
                id=str(tool_call.get("id") or f"qwen_tool_{index}"),
                type=str(tool_call.get("type") or "function"),
                function=CompatToolFunction(
                    name=str(function.get("name") or ""),
                    arguments=str(function.get("arguments") or "{}"),
                ),
            )
        )
    return CompatAssistantMessage(
        content=content,
        tool_calls=tool_calls,
        metadata={
            "finish_reason": choice.get("finish_reason"),
            "choice0": _json_safe(choice),
        },
    )


def _post_chat_completion_stream(
    payload: dict[str, Any],
    timeout: float | None,
    config: QwenChatConfig,
) -> dict[str, Any]:
    """Post chat completion stream."""
    headers = {"Content-Type": "application/json",
               "Accept": "text/event-stream"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    req = urllib.request.Request(
        _chat_url(config),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    content_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] = {}





    deadline = time.monotonic() + (timeout or config.timeout_seconds)
    try:
        with urllib.request.urlopen(req, timeout=timeout or config.timeout_seconds) as resp:
            for raw_line in resp:
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        "Qwen chat stream exceeded wall-clock deadline "
                        f"({timeout or config.timeout_seconds}s; gateway "
                        "trickle-hang); retryable")
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for ch in chunk.get("choices") or []:
                    delta = ch.get("delta") or {}
                    c = delta.get("content")
                    if isinstance(c, str):
                        content_parts.append(c)
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Qwen chat API returned HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Qwen chat API request failed: {e}") from e
    if not content_parts:




        raise RuntimeError("Qwen chat stream completed with zero content deltas "
                           "(gateway broken-profile flap); retryable")
    return {
        "choices": [{"message": {"role": "assistant",
                                 "content": "".join(content_parts)},
                     "finish_reason": finish_reason or "stop"}],
        "usage": usage,
    }


def _post_chat_completion(
    payload: dict[str, Any],
    timeout: float | None,
    config: QwenChatConfig,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    req = urllib.request.Request(
        _chat_url(config),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:







        deadline = time.monotonic() + (timeout or config.timeout_seconds)
        with urllib.request.urlopen(req, timeout=timeout or config.timeout_seconds) as resp:
            chunks: list[bytes] = []
            _read1 = getattr(resp, "read1", None) or resp.read
            while True:
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        "Qwen chat response exceeded wall-clock deadline "
                        f"({timeout or config.timeout_seconds}s; gateway "
                        "trickle-hang on non-streaming read); retryable")
                chunk = _read1(65536)
                if not chunk:
                    break
                chunks.append(chunk)
            raw = b"".join(chunks).decode("utf-8")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Qwen chat API returned HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Qwen chat API request failed: {e}") from e
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Qwen chat API returned non-JSON response: {raw[:1000]}") from e


def _rb_key_tag(api_key: str | None) -> str:
    k2 = os.environ.get("OPENAI_API_KEY_II", "")
    return "II" if (k2 and api_key == k2) else "I"


def _rb_rate_gate(base_url: str | None, api_key: str | None = None) -> None:
    """Rb rate gate."""
    cfgp = os.environ.get("QWEN_CHAT_RATE_CONFIG")
    if not cfgp:
        return
    import fcntl
    high = os.environ.get("RB_API_PRIO", "1") == "0"

    tag = _rb_key_tag(api_key)
    endpoint_tag = hashlib.sha256((base_url or "").encode("utf-8")).hexdigest()[:12]
    state = os.path.join(tempfile.gettempdir(), f"evomoskill_rate_{endpoint_tag}_{tag}.state")
    while True:
        try:
            with open(cfgp) as fh:
                cfg = json.load(fh)
            kc = (cfg.get("keys") or {}).get(tag) or {}
            rpm = float(kc.get("rpm", cfg.get("rpm", 900)))
            res = float(kc.get("reserve_high", cfg.get("reserve_high", 0.0)))
            cap = rpm if high else rpm * (1.0 - res)
        except Exception:  # noqa: BLE001
            cap = 600.0
        now = time.time()
        with open(state + ".lock", "a+") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                with open(state) as fh:
                    ts = [float(x) for x in fh.read().split()]
            except Exception:  # noqa: BLE001
                ts = []
            ts = [t for t in ts if now - t < 60.0]
            ok = len(ts) < cap
            if ok:
                ts.append(now)
            with open(state + ".tmp", "w") as fh:
                fh.write(" ".join(f"{t:.3f}" for t in ts))
            os.replace(state + ".tmp", state)
            fcntl.flock(lk, fcntl.LOCK_UN)
        if ok:
            return
        time.sleep(0.2 + 0.8 * random.random())


def _chat_messages_impl(
    messages: list[dict[str, Any]],
    max_completion_tokens: int,
    retries: int,
    stage: str,
    *,
    role: str,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    return_message: bool = False,
    deployment: str | None = None,
    timeout: float | None = None,
    temperature: float | None = None,
) -> tuple[Any, dict[str, int]]:
    config = OPTIMIZER_CONFIG if role == "optimizer" else TARGET_CONFIG
    model_name = deployment or config.deployment

    is_qwen = "qwen" in model_name.lower()
    token_cap = min(max_completion_tokens, config.max_tokens)
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": _json_safe(messages),
    }
    if is_qwen:
        payload["max_tokens"] = token_cap



        payload["chat_template_kwargs"] = {"enable_thinking": bool(config.enable_thinking)}





        if _parse_bool(os.environ.get("QWEN_CHAT_TOP_LEVEL_ENABLE_THINKING"), False):
            payload["enable_thinking"] = bool(config.enable_thinking)
    else:


        payload["max_completion_tokens"] = token_cap














        _ml = model_name.lower()
        if "kimi" in _ml or "deepseek" in _ml:
            payload["enable_thinking"] = bool(config.enable_thinking)
            if "kimi" in _ml:
                payload["chat_template_kwargs"] = {
                    "enable_thinking": bool(config.enable_thinking)}
    if config.temperature is not None:
        payload["temperature"] = config.temperature


    if temperature is not None:
        payload["temperature"] = float(temperature)



    _omit = os.environ.get("QWEN_CHAT_OMIT_TEMPERATURE_FOR", "")
    if _omit and any(t and t in model_name.lower() for t in _omit.lower().split(",")):
        payload.pop("temperature", None)
    if tools:
        payload["tools"] = _json_safe(tools)
        if tool_choice is not None:
            payload["tool_choice"] = _json_safe(tool_choice)








    _use_stream = "kimi" in model_name.lower()
    if _use_stream:
        payload["stream"] = True
        payload.setdefault("stream_options", {"include_usage": True})

    last_err: Exception | None = None



    _extra = int(os.environ.get("QWEN_CHAT_TRANSIENT_RETRIES", "0") or 0)
    attempt = -1
    while True:
        attempt += 1
        if attempt >= retries:
            _msg = str(last_err or "").lower()
            _transient = any(k in _msg for k in (
                "http 429", "http 406", "http 500", "http 502", "http 503",
                "http 504", "timed out", "timeout", "connection", "retryable",
                "remotedisconnected", "remote end closed", "only 1 is allowed"))
            if not (_extra and _transient and attempt < retries + _extra):
                break
        try:
            _rb_rate_gate(config.base_url, config.api_key)
            data = (_post_chat_completion_stream(payload, timeout, config)
                    if _use_stream else
                    _post_chat_completion(payload, timeout, config))
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"Qwen chat API returned no choices: {data}")
            choice0 = choices[0]
            message = choice0.get("message") or {}
            text = message.get("content") or ""
            if not isinstance(text, str):
                text = json.dumps(text, ensure_ascii=False)
            usage_info = _usage_from_payload(data)
            tracker.record(stage, usage_info["prompt_tokens"], usage_info["completion_tokens"])
            if return_message:
                return _compat_message_from_payload(message, choice0), usage_info
            return text, usage_info
        except Exception as e:  # noqa: BLE001
            last_err = e
            if os.environ.get("QWEN_CHAT_RATE_CONFIG") and "HTTP 429" in str(e):
                try:
                    with open("/dev/shm/rb_429.log", "a") as _fh:
                        _fh.write(f"{time.time():.1f} {model_name} {_rb_key_tag(config.api_key)}\n")
                except Exception:  # noqa: BLE001
                    pass
            if _extra and attempt >= retries - 1:
                time.sleep(min(60.0, 5.0 + 55.0 * random.random()))
            else:
                time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"Qwen chat call failed after {attempt} retries: {last_err}")


def configure_qwen_chat(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float | str | None = None,
    timeout_seconds: float | str | None = None,
    max_tokens: int | str | None = None,
    enable_thinking: bool | str | None = None,
    optimizer_base_url: str | None = None,
    optimizer_api_key: str | None = None,
    optimizer_temperature: float | str | None = None,
    optimizer_timeout_seconds: float | str | None = None,
    optimizer_max_tokens: int | str | None = None,
    optimizer_enable_thinking: bool | str | None = None,
    target_base_url: str | None = None,
    target_api_key: str | None = None,
    target_temperature: float | str | None = None,
    target_timeout_seconds: float | str | None = None,
    target_max_tokens: int | str | None = None,
    target_enable_thinking: bool | str | None = None,
) -> None:
    with _config_lock:
        if base_url is not None:
            os.environ["QWEN_CHAT_BASE_URL"] = str(base_url).strip()
        if api_key is not None:
            os.environ["QWEN_CHAT_API_KEY"] = str(api_key).strip()
        if temperature is not None:
            os.environ["QWEN_CHAT_TEMPERATURE"] = str(temperature).strip()
        if timeout_seconds is not None:
            os.environ["QWEN_CHAT_TIMEOUT_SECONDS"] = str(timeout_seconds)
        if max_tokens is not None:
            os.environ["QWEN_CHAT_MAX_TOKENS"] = str(max_tokens)
        if enable_thinking is not None:
            os.environ["QWEN_CHAT_ENABLE_THINKING"] = (
                "true" if _parse_bool(enable_thinking) else "false"
            )
        _update_config(
            OPTIMIZER_CONFIG,
            "optimizer",
            base_url=optimizer_base_url if optimizer_base_url is not None else base_url,
            api_key=optimizer_api_key if optimizer_api_key is not None else api_key,
            temperature=(
                optimizer_temperature
                if optimizer_temperature is not None
                else temperature
            ),
            timeout_seconds=(
                optimizer_timeout_seconds
                if optimizer_timeout_seconds is not None
                else timeout_seconds
            ),
            max_tokens=optimizer_max_tokens if optimizer_max_tokens is not None else max_tokens,
            enable_thinking=(
                optimizer_enable_thinking
                if optimizer_enable_thinking is not None
                else enable_thinking
            ),
        )
        _update_config(
            TARGET_CONFIG,
            "target",
            base_url=target_base_url if target_base_url is not None else base_url,
            api_key=target_api_key if target_api_key is not None else api_key,
            temperature=target_temperature if target_temperature is not None else temperature,
            timeout_seconds=(
                target_timeout_seconds
                if target_timeout_seconds is not None
                else timeout_seconds
            ),
            max_tokens=target_max_tokens if target_max_tokens is not None else max_tokens,
            enable_thinking=(
                target_enable_thinking
                if target_enable_thinking is not None
                else enable_thinking
            ),
        )


def _update_config(
    config: QwenChatConfig,
    role: str,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float | str | None = None,
    timeout_seconds: float | str | None = None,
    max_tokens: int | str | None = None,
    enable_thinking: bool | str | None = None,
) -> None:
    env_prefix = role.upper()
    if base_url is not None:
        config.base_url = str(base_url).strip() or config.base_url
        os.environ[f"{env_prefix}_QWEN_CHAT_BASE_URL"] = config.base_url
    if api_key is not None:
        config.api_key = str(api_key).strip()
        os.environ[f"{env_prefix}_QWEN_CHAT_API_KEY"] = config.api_key
    if temperature is not None:
        raw = str(temperature).strip()
        config.temperature = float(raw) if raw else None
        os.environ[f"{env_prefix}_QWEN_CHAT_TEMPERATURE"] = raw
    if timeout_seconds is not None:
        config.timeout_seconds = float(timeout_seconds)
        os.environ[f"{env_prefix}_QWEN_CHAT_TIMEOUT_SECONDS"] = str(timeout_seconds)
    if max_tokens is not None:
        config.max_tokens = int(max_tokens)
        os.environ[f"{env_prefix}_QWEN_CHAT_MAX_TOKENS"] = str(max_tokens)
    if enable_thinking is not None:
        config.enable_thinking = _parse_bool(enable_thinking)
        os.environ[f"{env_prefix}_QWEN_CHAT_ENABLE_THINKING"] = (
            "true" if config.enable_thinking else "false"
        )


def get_max_tokens() -> int:
    return TARGET_CONFIG.max_tokens


def chat_optimizer(
    system: str,
    user: str,
    max_completion_tokens: int = 16384,
    retries: int = 5,
    stage: str = "optimizer",
    reasoning_effort: str | None = None,
    timeout: float | None = None,
    temperature: float | None = None,
) -> tuple[str, dict[str, int]]:
    del reasoning_effort
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return _chat_messages_impl(
        messages,
        max_completion_tokens,
        retries,
        stage,
        role="optimizer",
        timeout=timeout,
        temperature=temperature,
    )


def chat_target(
    system: str,
    user: str,
    max_completion_tokens: int = 16384,
    retries: int = 5,
    stage: str = "target",
    reasoning_effort: str | None = None,
    timeout: float | None = None,
    temperature: float | None = None,
) -> tuple[str, dict[str, int]]:
    del reasoning_effort
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return _chat_messages_impl(
        messages,
        max_completion_tokens,
        retries,
        stage,
        role="target",
        timeout=timeout,
        temperature=temperature,
    )


def chat_optimizer_messages(
    messages: list[dict[str, Any]],
    max_completion_tokens: int = 16384,
    retries: int = 5,
    stage: str = "optimizer",
    reasoning_effort: str | None = None,
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    return_message: bool = False,
    timeout: float | None = None,
    temperature: float | None = None,
) -> tuple[Any, dict[str, int]]:
    del reasoning_effort
    return _chat_messages_impl(
        messages,
        max_completion_tokens,
        retries,
        stage,
        role="optimizer",
        tools=tools,
        tool_choice=tool_choice,
        return_message=return_message,
        timeout=timeout,
        temperature=temperature,
    )


def chat_target_messages(
    messages: list[dict[str, Any]],
    max_completion_tokens: int = 16384,
    retries: int = 5,
    stage: str = "target",
    reasoning_effort: str | None = None,
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    return_message: bool = False,
    timeout: float | None = None,
    temperature: float | None = None,
) -> tuple[Any, dict[str, int]]:
    del reasoning_effort
    return _chat_messages_impl(
        messages,
        max_completion_tokens,
        retries,
        stage,
        role="target",
        tools=tools,
        tool_choice=tool_choice,
        return_message=return_message,
        timeout=timeout,
        temperature=temperature,
    )


def get_token_summary() -> dict[str, dict[str, int]]:
    return tracker.summary()


def reset_token_tracker() -> None:
    tracker.reset()


def set_reasoning_effort(effort: str | None) -> None:
    del effort


def set_target_deployment(deployment: str) -> None:
    TARGET_CONFIG.deployment = deployment or default_model_for_backend("qwen_chat")
    os.environ["TARGET_DEPLOYMENT"] = TARGET_CONFIG.deployment


def set_optimizer_deployment(deployment: str) -> None:
    OPTIMIZER_CONFIG.deployment = deployment or default_model_for_backend("qwen_chat")
    os.environ["OPTIMIZER_DEPLOYMENT"] = OPTIMIZER_CONFIG.deployment
