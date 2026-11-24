# ELN-Research-Agent (`eln_agent_v2`)

Autonomous research agent runtime and open benchmark harness for Electronic Lab Notebook (ELN) MCP servers.

## Installation

```bash
pip install -e ".[dev]"
```

For offline environments where `httpx` and `pytest` are already installed:

```bash
pip install -e . --no-build-isolation --no-deps
```

## Configuration

All runtime settings are loaded from environment variables via `eln_agent_v2.config.load_config()`:

| Variable | Default | Description |
| --- | --- | --- |
| `ELN_AGENT_LLM_PROVIDER` | `openai_compatible` | `openai_compatible`, `anthropic`, or `omp` |
| `ELN_AGENT_LLM_BASE_URL` | `http://127.0.0.1:8081/v1` | Base URL for HTTP LLM endpoint (falls back to `STRATA_BASE_URL`) |
| `STRATA_BASE_URL` | `http://127.0.0.1:8081/v1` | Local Strata OpenAI-compatible server base URL |
| `ELN_AGENT_LLM_MODEL` | `""` | Model identifier (for `omp`, selector such as `deepseek/deepseek-flash`) |
| `ELN_AGENT_OMP_BIN` | `omp` | Executable path or command string for the `omp` CLI provider |
| `ELN_AGENT_THINKING` | `""` | Optional `--thinking` level passed to `omp` (e.g., `off`, `low`, `medium`, `high`) |
| `ELN_AGENT_LLM_API_KEY` | `""` | API key (falls back to `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`) |
| `ELN_AGENT_LLM_TIMEOUT` | `120.0` | LLM request or CLI subprocess timeout in seconds |
| `ELN_AGENT_NATIVE_TOOLS` | `true` | Set `false` to use ReAct JSON tool-envelope fallback |
| `ELN_AGENT_COST_PER_1M_IN` | `0.0` | Input token cost rate (USD per 1M tokens) |
| `ELN_AGENT_COST_PER_1M_OUT` | `0.0` | Output token cost rate (USD per 1M tokens) |
| `ELN_MCP_COMMAND` | `""` | Command argv (JSON list or shell-split string) for the ELN stdio MCP server |
| `ELN_COMMUNITY_MCP_EXE` | `""` | Executable path for the ELN Community MCP server (fallback when `ELN_MCP_COMMAND` is unset) |
| `ELN_COMMUNITY_PLUGINS` | `None` | Optional path to ELN Community plugins directory |
| `ELN_V1_SRC` | `None` | Optional path to ELN v1 reference sources |
| `ELN_AGENT_MCP_TIMEOUT` | `120.0` | MCP JSON-RPC call timeout in seconds |
| `ELN_AGENT_MCP_MAX_RESPONSE_CHARS` | `400000` | Maximum allowed MCP tool response length |
| `ELN_AGENT_DATA_DIR` | `None` | Optional external data directory |

## Components

- `eln_agent_v2.config`: Environment-driven `AgentConfig` loader and command parser.
- `eln_agent_v2.mcp_client`: Newline-delimited JSON-RPC 2.0 `StdioMCP` client with read-only `WRITE_TOOLS` refusal by default, `tool_allowlist`, call accounting (`CallLog`), and response-size caps.
- `eln_agent_v2.llm`: `LLMProtocol`, `UsageRow`, `ToolResponse`, `ScriptedLLM`, `OpenAICompatibleLLM` (native tool calling + ReAct JSON envelope fallback), `AnthropicMessagesLLM`, and `OmpCliLLM` (`omp --print --mode json` NDJSON adapter with `@<prompt_file>` transport).
- `eln_agent_v2.gateway`: Holdout-enforcing `MaskedMcpProxy`, `HoldoutSpec`, `ElnGateway`, and read-only `ZoteroGateway`.
- `eln_agent_v2.ontology`: Domain ontology loader (`ontology.json`), item context attribute parser (`parse_item_context`), and verbatim span verification (`verify_verbatim_span`).
- `eln_agent_v2.reasoning`: Comparability rules (`assess_pair`), deterministic `DerivedCalc` operations, path scrubbing (`scrub_paths`), and synthesis provenance/numeric guards (`verify_synthesis`).
- `eln_agent_v2.workflows`: Grounded interactive QA (`run_interactive_v2`) and autonomous discovery (`run_discovery_v2`) workflows.
- `eln_agent_v2.evaluation`: 6-arm QA and 4-arm discovery runners (`arms`), automated metrics (`metrics`), student-blind review packet builder (`blinded_forms`), exact statistical tests (`stats`), and CLI (`eln_agent_v2.evaluation.cli`).
- `benchmarks/ELN-ReasonBench-Open`: Clean empty-Format-6 SQLite benchmark generator (`bootstrap.py`), 36-item QA suite (`qa_suite.json`), 8 discovery targets (`discovery_targets.json`), public literature catalog (`literature_catalog.json`), and Zotero fixture MCP server (`zotero_fixture_mcp.py`).

## Testing

```bash
pytest -q
```
