#!/usr/bin/env python3
"""Generate reference-skill key points from an explicitly provided trajectory."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
from pathlib import Path
from typing import Literal

import json_repair
from prompts import GENERATE_KEY_POINTS_PROMPT_TEMPLATE


def _load_env() -> None:
    candidates = [
        Path(__file__).resolve().parents[3] / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    for dotenv in candidates:
        if not dotenv.exists():
            continue
        for line in dotenv.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


def _read(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"missing file: {path}")
    return path.read_text(encoding="utf-8", errors="replace").strip()


def _resolve_paths(
    base_dir: Path,
    task_id: str,
    trajectory: Path,
    task_dir_override: Path | None = None,
) -> tuple[Path, Path, list[Path], Path]:
    tasks_root = base_dir / "tasks"

    task_dir = task_dir_override or (tasks_root / task_id)
    if not task_dir.exists():
        raise FileNotFoundError(f"task not found: {task_dir}")

    instruction = task_dir / "instruction.md"
    tests_dir = task_dir / "tests"

    verifier_paths = []
    for name in ["test_outputs.py", "test.sh"]:
        p = tests_dir / name
        if p.exists():
            verifier_paths.append(p)

    if not verifier_paths:
        raise FileNotFoundError(f"no verifier found under: {tests_dir}")

    if not trajectory.is_file():
        raise FileNotFoundError(f"trajectory not found: {trajectory}")

    return task_dir, instruction, verifier_paths, trajectory


def _summarize_tool_use(tool_use: dict) -> str:
    tool = str(tool_use.get("tool", "")).strip() or "unknown_tool"
    status = str(tool_use.get("status", "")).strip()
    in_obj = tool_use.get("input")
    out_obj = tool_use.get("output")
    parts = [f"tool={tool}"]
    if status:
        parts.append(f"status={status}")
    if isinstance(in_obj, dict) and in_obj:
        keys = ",".join(sorted(str(k) for k in in_obj.keys()))
        parts.append(f"input_keys={keys}")
    if isinstance(out_obj, dict) and out_obj:
        keys = ",".join(sorted(str(k) for k in out_obj.keys()))
        parts.append(f"output_keys={keys}")
    return "; ".join(parts)


def _format_dataclaw_trajectory(obj: dict) -> str:
    messages = obj.get("messages")
    if not isinstance(messages, list):
        return json.dumps(obj, ensure_ascii=False)

    lines: list[str] = []
    for i, msg in enumerate(messages, start=1):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "unknown"))
        lines.append(f"[{i}] role={role}")

        thinking = msg.get("thinking")
        if isinstance(thinking, str) and thinking.strip():
            lines.append(f"thinking: {thinking.strip()}")

        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            lines.append(f"content: {content.strip()}")

        tool_uses = msg.get("tool_uses")
        if isinstance(tool_uses, list) and tool_uses:
            for t_idx, tool_use in enumerate(tool_uses, start=1):
                if isinstance(tool_use, dict):
                    lines.append(f"tool_use[{t_idx}]: {_summarize_tool_use(tool_use)}")

    if not lines:
        return json.dumps(obj, ensure_ascii=False)
    return "\n".join(lines)


def _read_trajectory(path: Path) -> str:
    raw = _read(path)
    if not raw:
        return raw
    try:
        parsed = json_repair.loads(raw)
    except json.JSONDecodeError:
        return raw

    if isinstance(parsed, dict) and isinstance(parsed.get("messages"), list):
        return _format_dataclaw_trajectory(parsed)
    return raw


def _build_verifier_blob(verifier_paths: list[Path]) -> str:
    chunks: list[str] = []
    for p in verifier_paths:
        chunks.append(f"# Verifier File: {p.name}")
        chunks.append(_read(p))
    return "\n\n".join(chunks)


def _get_provider() -> Literal["openai", ""]:
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return ""


def _call_llm(prompt: str, model: str, stream_output: bool = True) -> str:
    provider = _get_provider()
    if provider == "openai":
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai client not installed") from exc
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        try:
            response = client.responses.create(
                model=model,
                input=prompt,
                reasoning_effort="low",
            )
        except TypeError as exc:
            if "reasoning_effort" not in str(exc):
                raise
            response = client.responses.create(
                model=model,
                input=prompt,
            )
        print("=================")
        print(response)
        print("=================")
        output_text = (response.output_text or "").strip()
        if stream_output and output_text:
            print(output_text)
        if not output_text:
            raise RuntimeError("model returned empty output_text")
        return output_text
    raise RuntimeError("No API key found (set OPENAI_API_KEY)")


def _extract_json_list(text: str) -> list[dict]:
    text = text.strip()
    print("=================")
    print(text)
    try:
        parsed = json_repair.loads(text)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict):
        for key in ("key_points", "points", "result"):
            value = parsed.get(key)
            if isinstance(value, list):
                if all(isinstance(item, dict) for item in value):
                    return value
                raise ValueError(f"'{key}' must be a list of JSON objects")

        raise ValueError("JSON object must contain list field: key_points/points/result")

    m = re.search(r"\[\s*{.*}\s*\]", text, flags=re.S)
    if not m:
        raise ValueError("model output is neither JSON object nor contains JSON list")
    extracted = json_repair.loads(m.group(0))
    if not isinstance(extracted, list):
        raise ValueError("fallback extracted JSON is not a list")
    if not all(isinstance(item, dict) for item in extracted):
        raise ValueError("fallback JSON list must contain only JSON objects")
    return extracted


def _generate_points_with_retries(
    prompt: str, model: str, max_tries: int, stream_output: bool = False
) -> tuple[str, list[dict]]:
    last_error: Exception | None = None
    for attempt in range(1, max_tries + 1):
        try:
            raw = _call_llm(prompt, model=model, stream_output=stream_output)
            points = _extract_json_list(raw)
            return raw, points
        except Exception as exc:
            last_error = exc
            if attempt < max_tries:
                print(f"Attempt {attempt}/{max_tries} failed: {exc}; retrying...", file=sys.stderr)
                time.sleep(1)
    raise RuntimeError(f"Failed after {max_tries} attempts: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate key points from a user-provided reference-skill trajectory")
    parser.add_argument("--task-id", required=True, help="Task folder name under evaluation/tasks")
    parser.add_argument(
        "--trajectory",
        type=Path,
        required=True,
        help="Explicit trajectory containing the reference skill and its use.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON path; default: <task-dir>/reference/skill-key-points.generated.json",
    )
    parser.add_argument("--raw-output", type=Path, help="Optional raw model text output path")
    parser.add_argument("--model", default="gpt-5-mini-2025-08-07")
    parser.add_argument(
        "--print-llm-input",
        action="store_true",
        default=False,
        help="Print the full prompt sent to the model before generation",
    )
    parser.add_argument(
        "--stream-llm-output",
        action="store_true",
        help="Stream and print model output to terminal in real time",
    )
    parser.add_argument(
        "--max-tries",
        type=int,
        default=3,
        help="Maximum number of tries for model generation/parsing (default: 3)",
    )
    parser.add_argument("--task-dir", type=Path, help="Override task directory (contains instruction.md, tests/)")
    args = parser.parse_args()
    _load_env()

    base_dir = Path(__file__).resolve().parents[3]

    try:
        task_dir, instruction_path, verifier_paths, trajectory_path = _resolve_paths(
            base_dir, args.task_id, args.trajectory,
            task_dir_override=args.task_dir,
        )

        task_instruction = _read(instruction_path)
        worker_trajectory = _read_trajectory(trajectory_path)
        task_verifier = _build_verifier_blob(verifier_paths)

        prompt = GENERATE_KEY_POINTS_PROMPT_TEMPLATE.format(
            task_instruction=task_instruction,
            worker_trajectory=worker_trajectory,
            task_verifier=task_verifier,
        )
        if args.print_llm_input:
            print("\n=== LLM Input Prompt Start ===\n")
            print(prompt)
            print("\n=== LLM Input Prompt End ===\n")

        raw, points = _generate_points_with_retries(
            prompt,
            model=args.model,
            max_tries=max(1, args.max_tries),
            stream_output=args.stream_llm_output,
        )

        output_path = args.output or (
            task_dir / "reference" / "skill-key-points.generated.json"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(points, indent=2, ensure_ascii=False), encoding="utf-8")

        if args.raw_output:
            args.raw_output.parent.mkdir(parents=True, exist_ok=True)
            args.raw_output.write_text(raw, encoding="utf-8")

        print(f"Task: {args.task_id}")
        print(f"Trajectory: {trajectory_path}")
        print(f"Verifier files: {', '.join(str(p) for p in verifier_paths)}")
        print(f"Wrote key points JSON: {output_path}")
        if args.raw_output:
            print(f"Wrote raw model output: {args.raw_output}")
        return 0

    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"HTTPError {e.code}: {body}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
