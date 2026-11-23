"""ScienceWorld environment adapter for SkillOpt.

Contract:
- Rollout runs each (task, variation) episode by driving a per-worker
  ScienceWorldEnv (Java-backed via jdk4py) with the target LLM.
- Each turn: build prompt (skill + task goal + current observation +
  valid action templates) → chat_target → parse <action>...</action> →
  env.step(action). Score is 0..100; we normalize to soft [0..1] and
  set hard=1 iff success (score>=100).
- Emits list[dict] with keys expected by the SkillOpt trainer.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
from dataclasses import dataclass

from skillopt.datasets.base import BatchSpec
from skillopt.envs.base import EnvAdapter
from skillopt.envs.scienceworld.dataloader import ScienceWorldLoader
from skillopt.model import chat_target

SYSTEM_TEMPLATE = (
    "You are an expert agent playing ScienceWorld, an interactive science text game.\n"
    "Each turn you read the observation and issue EXACTLY ONE text action wrapped in\n"
    "<action>...</action> tags. Prefer actions drawn from the listed valid templates;\n"
    "replace slot placeholders with concrete objects you can see. Reason briefly inside\n"
    "<think>...</think> tags before the action if you need to plan. Do not emit\n"
    "multi-line commands. Work step by step toward the goal.\n"
)


ACTION_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _extract_action(text: str) -> str | None:
    m = ACTION_RE.search(text or "")
    return m.group(1).strip() if m else None


def _extract_think(text: str) -> str | None:
    m = THINK_RE.search(text or "")
    return m.group(1).strip() if m else None


def _build_skill_block(skill_content: str) -> str:
    if not skill_content or not skill_content.strip():
        return ""
    return (
        "\n\n## Skill Knowledge\n"
        "Below is a skill document with learned strategies. Use these guidelines\n"
        "to inform your decisions:\n\n"
        f"{skill_content}\n"
    )


def _shorten(text: str, limit: int = 800) -> str:
    t = (text or "").strip()
    if len(t) <= limit:
        return t
    return t[:limit] + "…"


@dataclass
class ScienceWorldBatchRun:
    items: list[dict]
    workers: int

    def __iter__(self):
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)


class ScienceWorldAdapter(EnvAdapter):
    def __init__(
        self,
        *,
        vars_per_task_train: int = 2,
        vars_per_task_val: int = 1,
        vars_per_task_test: int = 3,
        num_tasks: int = 0,
        step_limit: int = 100,
        max_steps: int = 40,
        max_completion_tokens: int = 4096,
        max_valid_actions_shown: int = 20,
        workers: int = 4,
        analyst_workers: int = 4,
        failure_only: bool = False,
        minibatch_size: int = 8,
        edit_budget: int = 4,
        seed: int = 42,
        limit: int = 0,
        **_ignored,
    ) -> None:
        self.workers = int(max(1, workers))
        self.analyst_workers = int(analyst_workers)
        self.failure_only = bool(failure_only)
        self.minibatch_size = int(minibatch_size)
        self.edit_budget = int(edit_budget)
        self.max_steps = int(max_steps)
        self.max_completion_tokens = int(max_completion_tokens)
        self.step_limit = int(step_limit)
        self.max_valid_actions_shown = int(max_valid_actions_shown)
        self.dataloader = ScienceWorldLoader(
            vars_per_task_train=vars_per_task_train,
            vars_per_task_val=vars_per_task_val,
            vars_per_task_test=vars_per_task_test,
            num_tasks=num_tasks,
            step_limit=step_limit,
            seed=seed,
            limit=limit,
        )



    def setup(self, cfg: dict) -> None:
        super().setup(cfg)
        self.dataloader.setup(cfg)

    def get_dataloader(self):
        return self.dataloader

    def build_env_from_batch(self, batch: BatchSpec, **kwargs):
        return ScienceWorldBatchRun(items=list(batch.payload or []), workers=self.workers)

    def build_train_env(self, batch_size: int, seed: int, **kwargs):
        batch = self.dataloader.build_train_batch(batch_size=batch_size, seed=seed)
        return self.build_env_from_batch(batch)

    def build_eval_env(self, env_num: int, split: str, seed: int, **kwargs):
        batch = self.dataloader.build_eval_batch(env_num=env_num, split=split, seed=seed)
        return self.build_env_from_batch(batch)



    def _run_one(self, item: dict, skill_prompt: str, pred_dir: str) -> dict:
        """Run one ScienceWorld episode. Owns its own env instance."""
        from skillopt.envs.scienceworld.dataloader import _ensure_jdk4py_on_path
        _ensure_jdk4py_on_path()
        from scienceworld import ScienceWorldEnv
        task = str(item["task"])
        var = int(item["variation"])
        result: dict = {
            "id": str(item["id"]),
            "task_type": task,
            "task": task,
            "variation": var,
            "hard": 0,
            "soft": 0.0,
            "n_turns": 0,
            "agent_ok": True,
            "fail_reason": "",
        }
        env = None
        try:
            env = ScienceWorldEnv("", envStepLimit=self.step_limit)
            env.load(task, var)
            obs, _info = env.reset()
            goal = env.get_task_description()
            result["task_description"] = goal
            conversation: list[dict] = []
            best_score = 0.0
            done = False
            for step_idx in range(self.max_steps):
                if done:
                    break

                try:
                    valids = env.get_possible_actions() or []
                except Exception:  # noqa: BLE001
                    valids = []
                shown = valids[: self.max_valid_actions_shown]
                user_msg = (
                    f"{skill_prompt}"
                    f"## Task\n{goal}\n\n"
                    f"## Observation (step {step_idx})\n{_shorten(obs)}\n\n"
                    f"## Valid action templates (up to {self.max_valid_actions_shown})\n"
                    + "\n".join(f"- {t}" for t in shown)
                    + "\n\n"
                    "Reply with <think>brief plan</think><action>ONE concrete action</action>."
                )
                response, _usage = chat_target(
                    system=SYSTEM_TEMPLATE,
                    user=user_msg,
                    max_completion_tokens=self.max_completion_tokens,
                    retries=5,
                    stage="rollout",
                    timeout=None,
                )
                response = (response or "").strip()
                action = _extract_action(response) or "look around"
                obs, reward, done, info = env.step(action)
                score = float((info or {}).get("score", 0) or reward or 0)
                if score > best_score:
                    best_score = score
                conversation.append({
                    "step": step_idx,
                    "action": action,
                    "reasoning": _extract_think(response),
                    "model_response": response,
                    "env_feedback": _shorten(obs, 400),
                    "score": score,
                    "done": bool(done),
                })
                if score >= 100:
                    done = True
                    break
            n_turns = len(conversation)
            won = best_score >= 100
            result.update({
                "hard": 1 if won else 0,
                "soft": max(0.0, min(1.0, best_score / 100.0)),
                "n_turns": n_turns,
                "fail_reason": (
                    "" if won else (
                        f"Timeout after {self.max_steps} steps (best score {best_score:.0f}/100)"
                        if not done else
                        f"Episode ended without success (best score {best_score:.0f}/100)"
                    )
                ),
            })





            if pred_dir:
                conv_dir = os.path.join(pred_dir, str(result["id"]))
                os.makedirs(conv_dir, exist_ok=True)
                with open(os.path.join(conv_dir, "conversation.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(conversation, f, ensure_ascii=False, indent=2)
        except Exception as exc:  # noqa: BLE001
            result["agent_ok"] = False
            result["fail_reason"] = f"exception: {exc}"
        finally:
            if env is not None:
                try:
                    env.shutdown()
                except Exception:  # noqa: BLE001
                    pass
        return result

    def rollout(
        self,
        env_manager,
        skill_content: str,
        out_dir: str,
        **kwargs,
    ) -> list[dict]:
        items = list(env_manager) if isinstance(env_manager, ScienceWorldBatchRun) else list(env_manager or [])
        if not items:
            return []
        skill_prompt = _build_skill_block(skill_content)
        pred_dir = os.path.join(out_dir or "", "predictions") if out_dir else ""
        n_workers = min(self.workers, len(items))
        results: list[dict] = [None] * len(items)  # type: ignore[list-item]

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = {
                ex.submit(self._run_one, items[i], skill_prompt, pred_dir): i
                for i in range(len(items))
            }
            for fut in concurrent.futures.as_completed(futures):
                idx = futures[fut]
                try:
                    results[idx] = fut.result()
                except Exception as exc:  # noqa: BLE001
                    results[idx] = {
                        "id": str(items[idx].get("id", f"env_{idx:03d}")),
                        "task_type": str(items[idx].get("task", "unknown")),
                        "hard": 0,
                        "soft": 0.0,
                        "n_turns": 0,
                        "agent_ok": False,
                        "fail_reason": f"worker exception: {exc}",
                    }
        return [r for r in results if r is not None]



    def get_task_types(self) -> list[str]:
        self.dataloader._enumerate()
        seen: list[str] = []
        for item in (self.dataloader.train_items + self.dataloader.val_items + self.dataloader.test_items):
            tt = str(item.get("task_type") or "unknown")
            if tt not in seen:
                seen.append(tt)
        return seen or ["scienceworld"]
