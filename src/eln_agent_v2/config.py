from __future__ import annotations

import json
import os
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_OPENAI_BASE_URL = "http://127.0.0.1:8081/v1"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"


@dataclass(frozen=True)
class AgentConfig:
    llm_provider: str = "openai_compatible"
    llm_base_url: str = DEFAULT_OPENAI_BASE_URL
    llm_model: str = ""
    llm_api_key: str = ""
    llm_timeout: float = 120.0
    llm_enable_native_tools: bool = True
    llm_cost_per_1m_in: float = 0.0
    llm_cost_per_1m_out: float = 0.0
    eln_mcp_command: tuple[str, ...] = ()
    mcp_timeout: float = 120.0
    mcp_max_response_chars: int = 400_000
    data_dir: Path | None = None


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def _parse_command(raw: str | None) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return ()
    stripped = raw.strip()
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
            raise ValueError("ELN_MCP_COMMAND JSON value must be a list of strings")
        return tuple(parsed)
    return tuple(shlex.split(stripped))


def load_config(env: Mapping[str, str] | None = None) -> AgentConfig:
    src = os.environ if env is None else env
    provider = src.get("ELN_AGENT_LLM_PROVIDER", "openai_compatible").strip().lower() or "openai_compatible"
    default_url = DEFAULT_ANTHROPIC_BASE_URL if provider == "anthropic" else DEFAULT_OPENAI_BASE_URL
    base_url = src.get("ELN_AGENT_LLM_BASE_URL", "").strip() or default_url

    api_key = src.get("ELN_AGENT_LLM_API_KEY", "").strip()
    if not api_key:
        fallback_var = "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY"
        api_key = src.get(fallback_var, "").strip()

    data_dir_raw = src.get("ELN_AGENT_DATA_DIR", "").strip()
    return AgentConfig(
        llm_provider=provider,
        llm_base_url=base_url,
        llm_model=src.get("ELN_AGENT_LLM_MODEL", "").strip(),
        llm_api_key=api_key,
        llm_timeout=float(src.get("ELN_AGENT_LLM_TIMEOUT", "120.0")),
        llm_enable_native_tools=_parse_bool(src.get("ELN_AGENT_NATIVE_TOOLS"), True),
        llm_cost_per_1m_in=float(src.get("ELN_AGENT_COST_PER_1M_IN", "0.0")),
        llm_cost_per_1m_out=float(src.get("ELN_AGENT_COST_PER_1M_OUT", "0.0")),
        eln_mcp_command=_parse_command(src.get("ELN_MCP_COMMAND")),
        mcp_timeout=float(src.get("ELN_AGENT_MCP_TIMEOUT", "120.0")),
        mcp_max_response_chars=int(src.get("ELN_AGENT_MCP_MAX_RESPONSE_CHARS", "400000")),
        data_dir=Path(data_dir_raw) if data_dir_raw else None,
    )
