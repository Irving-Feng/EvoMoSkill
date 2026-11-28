# Environment variables

Training and evaluation read `.env` in the repository root. Copy `.env.example` to `.env` and fill in the URLs and deployment IDs for your services. An exported shell variable takes precedence over the file. Empty file assignments are skipped. To load a different file, set `EVOMOSKILL_ENV_FILE` to its path.

## Model services

| Variable | Used for |
| --- | --- |
| `EVOMOSKILL_TARGET_BASE_URL` | Student's OpenAI-compatible API base URL |
| `EVOMOSKILL_TARGET_MODEL` | Student deployment used during training and evaluation |
| `EVOMOSKILL_TARGET_API_KEY` | Student credential, if required by the service |
| `EVOMOSKILL_TARGET_MAX_TOKENS` | Student completion limit during training |
| `EVOMOSKILL_OPTIMIZER_BASE_URL` | API base URL for the teacher and router |
| `EVOMOSKILL_OPTIMIZER_MODEL` | Teacher deployment and default evaluation router |
| `EVOMOSKILL_OPTIMIZER_API_KEY` | Credential for the optimizer service |
| `EVOMOSKILL_EVAL_ROUTER_MODEL` | Override the router deployment during evaluation |
| `OPENAI_BASE_URL` and `OPENAI_API_KEY` | Fallback values for the optimizer service |

For example, to use a separate router at evaluation time, set `EVOMOSKILL_EVAL_ROUTER_MODEL` to a deployment available at the optimizer URL. To check which required variables are exported in the current shell, run `evomoskill-doctor --require-model-config`. The training and evaluation CLIs also load `.env`. The doctor checks only the process environment.

## Sampling and request handling

| Variable | Example | Meaning |
| --- | --- | --- |
| `TARGET_QWEN_CHAT_TEMPERATURE` | `0.1` | Student sampling temperature |
| `OPTIMIZER_QWEN_CHAT_TEMPERATURE` | `1.0` | Optimizer sampling temperature |
| `TARGET_QWEN_CHAT_ENABLE_THINKING` | `false` | Student chat-template thinking switch |
| `OPTIMIZER_QWEN_CHAT_ENABLE_THINKING` | `false` | Optimizer chat-template thinking switch |
| `QWEN_CHAT_TOP_LEVEL_ENABLE_THINKING` | `0` | Use `1` if the gateway expects `enable_thinking` at the top level |
| `QWEN_CHAT_TRANSIENT_RETRIES` | `2` | Additional attempts after a transient request failure |
| `QWEN_CHAT_RATE_CONFIG` | Path to JSON | Cross-process request limits |

Use the literal temperature value `none` to let the server choose its default. For a backend-specific override, the chat client also reads `TARGET_QWEN_CHAT_*` and `OPTIMIZER_QWEN_CHAT_*` variables for `BASE_URL`, `API_KEY`, `MODEL`, `MAX_TOKENS` and `TIMEOUT_SECONDS`.

## Concurrency

| Variable | Controls |
| --- | --- |
| `EVOMOSKILL_WORKERS` | Training environment workers and the evaluation wrapper's worker count |
| `EVOMOSKILL_API_WORKERS` | Concurrent training model calls |
| `EVOMOSKILL_ANALYST_WORKERS` | Concurrent training analysis calls |
| `EVOMOSKILL_ROUTER_TIMEOUT` | Router timeout in seconds |
| `EVOMOSKILL_EVAL_NOCHUNK` | Set to `1` for one SearchQA evaluation worker pool across all items |

Explicit CLI worker options take precedence. These environment variables supply worker counts only when `--workers` or `--max_api_workers` is omitted. Lower model and analyst concurrency if your model service rate-limits parallel requests.

## Data and evaluation output

| Variable | Controls |
| --- | --- |
| `ALFWORLD_DATA` | Root of the ALFWorld game files |
| `EVOMOSKILL_SQ_FAMILY_MAP` | Alternate training map from SearchQA question ID to family |
| `SB_CONTEXT_TOTAL` | SpreadsheetBench history-compaction budget. Zero disables compaction |
| `SB_LLM_TIMEOUT_SECONDS` | Timeout for a SpreadsheetBench model request |
| `EVOMOSKILL_EVAL_PERTASK` | Any nonempty value writes per-item evaluation records |
| `EVOMOSKILL_EVAL_SAVE_SWEEP` | Setting `1` writes pre-evaluation expert retirements to the source library. Leave unset to keep these changes in memory |

## Shell wrapper paths and budgets

Set these in the shell that invokes `scripts/run_benchmark.sh` or `scripts/eval_frozen.sh`. The wrappers turn them into arguments before the Python CLI starts.

| Variable | Wrapper | Meaning |
| --- | --- | --- |
| `EVOMOSKILL_CONFIG` | Train | Training YAML |
| `EVOMOSKILL_SPLIT_DIR` | Both | Root containing the split directories |
| `EVOMOSKILL_OUT_ROOT` | Both | Output directory |
| `EVOMOSKILL_SB_DATA_ROOT` | Evaluate | Workbook root passed to `--sb_data_root` |
| `EVOMOSKILL_EVAL_MAX_TOKENS` | Evaluate | Completion-token cap |
| `EVOMOSKILL_EVAL_MAX_STEPS` | Evaluate | Rollout step limit |
| `EVOMOSKILL_EVAL_TRIALS` | Evaluate | Trials per evaluation condition |
| `PYTHON` | Both | Python interpreter, default `python3` |
