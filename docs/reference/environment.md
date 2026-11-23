# Environment variables

This reference covers supported variables exposed by `.env.example`, the training/evaluation CLIs, and public shell wrappers. Internal test and backend implementation switches are not public configuration.

## Environment-file loading

Training and evaluation read the repository-local `.env`, or the file selected by `EVOMOSKILL_ENV_FILE`. They do not search parent directories. Existing process-environment values always win over file values, and empty file assignments are ignored.

| Variable | Role |
|---|---|
| `EVOMOSKILL_ENV_FILE` | Explicit environment-file path; defaults to repository-local `.env` |

`evomoskill-doctor --require-model-config` inspects the current process environment; it does not load `.env` itself. Export variables in the current shell when using that check.

Start from the template:

```bash
cp .env.example .env
```

Never commit the resulting file.

## Model roles

The **target** is the frozen student/executor. The **optimizer** is the teacher/skill optimizer and default router role. Both use OpenAI-compatible chat endpoints.

| Variable | Description |
|---|---|
| `EVOMOSKILL_TARGET_BASE_URL` | Student endpoint. Training resolves environment over YAML; evaluation falls back to local loopback if unset |
| `EVOMOSKILL_TARGET_API_KEY` | Student credential; empty is permitted for an unauthenticated local server |
| `EVOMOSKILL_TARGET_MODEL` | Student deployment ID; overrides YAML during training and supplies evaluation default |
| `EVOMOSKILL_TARGET_MAX_TOKENS` | Training-time student completion-token cap; overrides YAML after CLI processing |
| `EVOMOSKILL_OPTIMIZER_BASE_URL` | Teacher/optimizer endpoint; required for training unless standard fallback or YAML supplies it |
| `EVOMOSKILL_OPTIMIZER_API_KEY` | Teacher/optimizer credential |
| `EVOMOSKILL_OPTIMIZER_MODEL` | Teacher/optimizer deployment ID and fallback evaluation router model |
| `EVOMOSKILL_EVAL_ROUTER_MODEL` | Optional dedicated evaluation router deployment; takes precedence over optimizer model |
| `OPENAI_BASE_URL` | Standard fallback for optimizer endpoint only |
| `OPENAI_API_KEY` | Standard fallback for optimizer credential only |

For evaluation, router model resolution is `EVOMOSKILL_EVAL_ROUTER_MODEL`, then `EVOMOSKILL_OPTIMIZER_MODEL`, then the built-in fallback. Set the first variable explicitly when router repeatability matters. Always configure deployment IDs accepted by your own server.

## Decoding and OpenAI-compatible transport

These values are the protocol/smoke defaults shown in `.env.example`; endpoint capabilities still take precedence.

| Variable | Example value | Description |
|---|---:|---|
| `TARGET_QWEN_CHAT_TEMPERATURE` | `0.1` | Student sampling temperature |
| `OPTIMIZER_QWEN_CHAT_TEMPERATURE` | `1.0` | Teacher/optimizer sampling temperature |
| `TARGET_QWEN_CHAT_ENABLE_THINKING` | `false` | Student chat-template thinking switch |
| `OPTIMIZER_QWEN_CHAT_ENABLE_THINKING` | `false` | Teacher/optimizer chat-template thinking switch |
| `QWEN_CHAT_TOP_LEVEL_ENABLE_THINKING` | `0` | Set to `1` only for gateways that also require top-level `enable_thinking` |
| `QWEN_CHAT_TRANSIENT_RETRIES` | `2` | Additional retries for transient chat-request failures |
| `QWEN_CHAT_RATE_CONFIG` | unset | Optional local JSON file selecting cross-process RPM limits |

Use literal temperature value `none` only when a server requires its own default rather than a client-provided temperature. The two thinking switches are gateway-specific; do not enable top-level thinking merely because the chat-template switch exists.

### Derived role variables

The CLIs populate lower-level variables for the vendored chat backend with `setdefault` semantics. Prefer the `EVOMOSKILL_*` variables above as the stable role-level interface.

- Student: `TARGET_QWEN_CHAT_BASE_URL`, `TARGET_QWEN_CHAT_API_KEY`, `TARGET_QWEN_CHAT_MODEL`, `TARGET_QWEN_CHAT_MAX_TOKENS`, `TARGET_QWEN_CHAT_TIMEOUT_SECONDS`, and `TARGET_QWEN_CHAT_ENABLE_THINKING`.
- Optimizer/router: `OPTIMIZER_QWEN_CHAT_BASE_URL`, `OPTIMIZER_QWEN_CHAT_API_KEY`, `OPTIMIZER_QWEN_CHAT_MODEL`, `OPTIMIZER_QWEN_CHAT_MAX_TOKENS`, `OPTIMIZER_QWEN_CHAT_TIMEOUT_SECONDS`, and `OPTIMIZER_QWEN_CHAT_ENABLE_THINKING`.

## Concurrency and routing

| Variable | Example value | Scope and meaning |
|---|---:|---|
| `EVOMOSKILL_WORKERS` | `8` | Training environment-build/discovery workers; also user-library evaluation wrapper workers |
| `EVOMOSKILL_API_WORKERS` | `8` | Training LLM API concurrency |
| `EVOMOSKILL_ANALYST_WORKERS` | `8` | Training analyst concurrency |
| `EVOMOSKILL_ROUTER_TIMEOUT` | `120` | Router-request timeout in seconds |
| `EVOMOSKILL_EVAL_NOCHUNK` | `1` | For SearchQA evaluation, use one worker pool over all items instead of per-chunk barriers |

Training worker variables apply after CLI overrides and therefore take precedence when set. Size them to endpoint quota and simulator capacity, not only CPU count.

## Benchmark payloads and execution

| Variable | Description |
|---|---|
| `ALFWORLD_DATA` | ALFWorld payload root used when manifests contain relative game files; `--alfworld_data` supplies it explicitly |
| `EVOMOSKILL_SQ_FAMILY_MAP` | Optional alternate SearchQA ID-to-family JSON for training; derive mappings from question text without gold-answer leakage |
| `SB_CONTEXT_TOTAL` | SpreadsheetBench history-compaction budget; `0` disables compaction |
| `SB_LLM_TIMEOUT_SECONDS` | SpreadsheetBench model-call timeout in seconds |

SpreadsheetBench workbooks and ALFWorld simulator assets are external payloads, not library artifacts. Optional SpreadsheetBench seed/template inputs are YAML file paths, default to empty strings, and must point to user-supplied files when used.

## Wrapper controls

These variables configure public shell launchers. They are not all read by the underlying Python parser directly.

| Variable | Used by | Meaning |
|---|---|---|
| `EVOMOSKILL_CONFIG` | Training wrappers | Replace selected `configs/paper/` YAML |
| `EVOMOSKILL_SPLIT_DIR` | Training and user-library evaluation wrappers | Split root passed as `--split_dir` or `--unseen_split` |
| `EVOMOSKILL_OUT_ROOT` | Training and user-library evaluation wrappers | Output directory |
| `EVOMOSKILL_TARGET_MODEL` | Training/evaluation and user-library wrapper | Student deployment ID |
| `EVOMOSKILL_SB_DATA_ROOT` | User-library evaluation wrapper | SpreadsheetBench workbook root passed as `--sb_data_root` |
| `EVOMOSKILL_EVAL_MAX_TOKENS` | User-library evaluation wrapper | Override evaluation completion cap |
| `EVOMOSKILL_EVAL_TRIALS` | User-library evaluation wrapper | Override evaluation trial count |
| `PYTHON` | Training and evaluation wrappers | Python interpreter; defaults to `python3` |

Additional wrapper arguments are forwarded to the underlying CLI. The evaluation wrapper syntax is `bash scripts/eval_frozen.sh <benchmark> <library-dir> [extra eval options]`.

## Evaluation output and mutation controls

| Variable | Description |
|---|---|
| `EVOMOSKILL_EVAL_SAVE_SWEEP` | If exactly `1`, persist pre-evaluation zero-hit retirement into the source library. Unset keeps sweep in memory |
| `EVOMOSKILL_EVAL_PERTASK` | Any nonempty value writes per-item trial results as JSONL |

Leave `EVOMOSKILL_EVAL_SAVE_SWEEP` unset for final evaluation. Per-task files and `--dump_predictions` output are evaluation artifacts, not new training data.

## Example

Local student with separately configured teacher and router (all hostnames and model IDs below are placeholders):

```dotenv
EVOMOSKILL_TARGET_BASE_URL=http://localhost:8000/v1
EVOMOSKILL_TARGET_API_KEY=
EVOMOSKILL_TARGET_MODEL=your-student-model
EVOMOSKILL_TARGET_MAX_TOKENS=16384

EVOMOSKILL_OPTIMIZER_BASE_URL=https://teacher.example.invalid/v1
EVOMOSKILL_OPTIMIZER_API_KEY=your-local-secret
EVOMOSKILL_OPTIMIZER_MODEL=your-teacher-model
EVOMOSKILL_EVAL_ROUTER_MODEL=your-router-model

TARGET_QWEN_CHAT_TEMPERATURE=0.1
OPTIMIZER_QWEN_CHAT_TEMPERATURE=1.0
TARGET_QWEN_CHAT_ENABLE_THINKING=false
OPTIMIZER_QWEN_CHAT_ENABLE_THINKING=false
QWEN_CHAT_TOP_LEVEL_ENABLE_THINKING=0
QWEN_CHAT_TRANSIENT_RETRIES=2

EVOMOSKILL_WORKERS=8
EVOMOSKILL_API_WORKERS=8
EVOMOSKILL_ANALYST_WORKERS=8
EVOMOSKILL_ROUTER_TIMEOUT=120
EVOMOSKILL_EVAL_NOCHUNK=1

SB_CONTEXT_TOTAL=0
SB_LLM_TIMEOUT_SECONDS=900
```

One-command evaluation override:

```bash
EVOMOSKILL_TARGET_MODEL=your-student-model \
evomoskill-eval \
  --bench searchqa \
  --lib_dir /path/to/your_library \
  --unseen_split data/searchqa_split \
  --out_root outputs/my_evaluation
```

## Secret-handling rules

1. **Use ignored files or injected secrets.** Prefer a secret manager or process environment in CI. Restrict permissions on `.env`, rate-limit configuration, and payload credentials.
2. **Never commit real credentials.** Keep them out of YAML, Markdown skills, route cards, evidence, precedents, prompts, command lines, logs, test fixtures, and documentation.
3. **Do not rely on one redaction pass.** Training redacts only `target_api_key` and `optimizer_api_key` in persisted `config.json`. Other files and logs are not generally sanitized.
4. **Treat endpoints and paths as sensitive metadata.** SearchQA `split_manifest.json` records source information; review it before redistribution.
5. **Avoid ambient-account surprises.** Explicitly set optimizer variables rather than unintentionally inheriting `OPENAI_BASE_URL` or `OPENAI_API_KEY` from another application.
6. **Minimize privilege and cost.** Use separate student/teacher credentials, narrow scopes, quotas, and rotation.
7. **Isolate generated-code execution.** Use a disposable container/VM with no sensitive mounts.
8. **Protect evaluation data.** Prediction dumps can contain gold answers. Do not send them to the teacher, use them for edits, or publish them contrary to dataset terms.
