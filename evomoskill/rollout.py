"""EvoMoSkill runtime utilities."""
from __future__ import annotations

import json
import os
import re
import threading
from typing import Any, Callable

from skillopt.envs.alfworld.rollout import (
    _build_skill_prompt,
    _extract_action,
    _extract_think,
    _get_task_type,
    build_alfworld_env,
)
from skillopt.model import chat_optimizer, chat_target

from .data_integrity import safe_task_id as _safe_task_id

ALF_ACTOR_SYSTEM = "You are an expert agent operating in the ALFRED Embodied Environment."


def _validated_result_ids(items: list[dict], result_ids: list[str] | None) -> list[str]:
    if result_ids is not None and len(result_ids) != len(items):
        raise ValueError("result_ids must contain exactly one ID per item")
    ids = [
        _safe_task_id(result_ids[idx] if result_ids is not None
                      else item.get("id", f"item_{idx:04d}"))
        for idx, item in enumerate(items)
    ]
    if len(set(ids)) != len(ids):
        raise ValueError("result IDs must be unique within a rollout batch")
    return ids


def _validated_slot_ids(result_ids: list[str] | None, count: int) -> list[str]:
    if result_ids is not None and len(result_ids) != count:
        raise ValueError("result_ids must contain exactly one ID per environment slot")
    ids = [_safe_task_id(result_ids[idx] if result_ids is not None
                         else f"env_{idx:03d}") for idx in range(count)]
    if len(set(ids)) != len(ids):
        raise ValueError("result IDs must be unique within a rollout batch")
    return ids



SW_ACTOR_SYSTEM = (
    "You are an expert agent playing ScienceWorld, an interactive science text game.\n"
    "Each turn you read the observation and issue EXACTLY ONE text action wrapped in\n"
    "<action>...</action> tags. Prefer actions drawn from the listed valid templates;\n"
    "replace slot placeholders with concrete objects you can see. Reason briefly inside\n"
    "<think>...</think> tags before the action if you need to plan. Do not emit\n"
    "multi-line commands. Work step by step toward the goal.\n"
)


def _sw_shorten(text: str, limit: int = 800) -> str:
    t = (text or "").strip()
    return t if len(t) <= limit else t[:limit] + "…"


class SWEnvPlaceholder:
    """Stand-in for the ALF env_manager on the scienceworld bench.

    SW episodes own a fresh per-item Java env (there is no persistent batch
    env to reuse), so the gate's build-once/reuse-once pattern collapses to a
    no-op placeholder that flows through the same call sites."""

    def __init__(self, items: list | None = None):
        self.items = list(items or [])

    def close(self) -> None:
        pass


def _sw_episode(item: dict, task_id: str, *, skill_fn, skill_prompt_const: str,
                chat_fn, role: str, max_steps: int, pred_dir: str,
                max_completion_tokens: int, react_format_retries: int,
                history_length: int, step_limit: int, max_valid: int,
                fr_stats: dict) -> dict:
    """Sw episode."""
    from skillopt.envs.scienceworld.dataloader import _ensure_jdk4py_on_path
    _ensure_jdk4py_on_path()
    from scienceworld import ScienceWorldEnv
    task = str(item.get("task") or item.get("task_type") or "")
    var = int(item.get("variation", 0))
    gamefile = str(item.get("gamefile") or task_id)
    result: dict = {
        "id": task_id, "task_type": task, "task": task, "variation": var,
        "gamefile": gamefile, "task_description": "",
        "hard": 0, "soft": 0.0, "n_turns": 0, "agent_ok": True,
        "fail_reason": "", "role": role,
    }
    env = None
    try:
        env = ScienceWorldEnv("", envStepLimit=step_limit)
        env.load(task, var)
        obs, _info = env.reset()
        goal = str(env.get_task_description() or "")
        result["task_description"] = goal
        meta = {"id": task_id, "gamefile": gamefile, "task_type": task,
                "task_description": goal}
        skill_prompt = skill_prompt_const
        if skill_fn is not None:
            skill_prompt = _build_skill_prompt(skill_fn(meta) or "")
        conversation: list[dict] = []
        history: list[tuple[str, str]] = []
        best_score = 0.0
        done = False
        for step_idx in range(max_steps):
            if done:
                break
            try:
                valids = env.get_possible_actions() or []
            except Exception:  # noqa: BLE001
                valids = []
            shown = valids[:max_valid]
            user_msg = f"{skill_prompt}## Task\n{goal}\n\n"
            if history_length and history:
                tail = history[-history_length:]
                user_msg += ("## Recent steps (oldest first)\n"
                             + "\n".join(f"- {a} => {o}" for a, o in tail) + "\n\n")
            user_msg += (
                f"## Observation (step {step_idx})\n{_sw_shorten(obs)}\n\n"
                f"## Valid action templates (up to {max_valid})\n"
                + "\n".join(f"- {t}" for t in shown)
                + "\n\nReply with <think>brief plan</think>"
                  "<action>ONE concrete action</action>."
            )
            response, n_re = _react_call_with_retry(
                chat_fn, system=SW_ACTOR_SYSTEM, user=user_msg,
                max_completion_tokens=max_completion_tokens, retries=5,
                stage=f"{role}_rollout", timeout=None,
                format_retries=react_format_retries)
            if n_re:
                with _RETRY_STATS_LOCK:
                    fr_stats["total"] += n_re
                    fr_stats["steps"] += 1
            if not response:
                response = ".dim empty model response\n<action>look around</action>"
            elif _extract_action(response) is None:
                response = response + "\n.dim missing action tag\n<action>look around</action>"
            action = _extract_action(response) or "look around"
            obs, reward, done, info = env.step(action)
            score = float((info or {}).get("score", 0) or reward or 0)
            if score > best_score:
                best_score = score
            fb = _sw_shorten(obs, 400)
            conversation.append({
                "step": step_idx, "action": action,
                "reasoning": _extract_think(response),
                "model_response": response, "env_feedback": fb,
                "reward": float(reward or 0), "score": score,
                "done": bool(done),
            })
            history.append((action, _sw_shorten(obs, 200)))
            if score >= 100:
                done = True
                break
        won = best_score >= 100
        result.update({
            "hard": 1 if won else 0,
            "soft": max(0.0, min(1.0, best_score / 100.0)),
            "n_turns": len(conversation),
            "fail_reason": (
                "" if won else (
                    f"Timeout after {max_steps} steps (best score {best_score:.0f}/100)"
                    if not done else
                    f"Episode ended without success (best score {best_score:.0f}/100)"
                )
            ),
        })
        if pred_dir:
            conv_dir = os.path.join(pred_dir, str(task_id))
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


def run_scienceworld_batch_with_chatfn(
    items: list[dict],
    *,
    skill_fn: Callable[[dict], str] | None = None,
    skill_content: str = "",
    chat_fn: Callable[..., str] | None = None,
    role: str = "student",
    max_steps: int = 40,
    out_root: str = "",
    max_api_workers: int = 8,
    max_completion_tokens: int = 4096,
    result_ids: list[str] | None = None,
    inject_skill: bool = True,
    temperature: float | None = None,
    react_format_retries: int = 0,
    history_length: int = 8,
    step_limit: int = 100,
    max_valid: int = 20,
) -> list[dict]:
    """Run scienceworld batch with chatfn."""
    import concurrent.futures

    if chat_fn is None:
        chat_fn = _default_chat_fn_factory(role, temperature=temperature)
    skill_prompt_const = _build_skill_prompt(skill_content) if inject_skill else ""
    pred_dir = os.path.join(out_root, "predictions") if out_root else ""
    if pred_dir:
        os.makedirs(pred_dir, exist_ok=True)
    fr_stats = {"total": 0, "steps": 0}
    n = len(items)
    safe_result_ids = _validated_result_ids(items, result_ids)
    results: list[dict | None] = [None] * n

    def _one(idx: int):
        item = items[idx]
        tid = safe_result_ids[idx]
        return idx, _sw_episode(
            item, tid, skill_fn=(skill_fn if inject_skill else None),
            skill_prompt_const=skill_prompt_const, chat_fn=chat_fn, role=role,
            max_steps=max_steps, pred_dir=pred_dir,
            max_completion_tokens=max_completion_tokens,
            react_format_retries=react_format_retries,
            history_length=history_length, step_limit=step_limit,
            max_valid=max_valid, fr_stats=fr_stats)

    workers = max(1, min(int(max_api_workers), n)) if n else 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_one, i): i for i in range(n)}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            try:
                _, r = fut.result()
            except Exception as exc:  # noqa: BLE001
                it = items[idx]
                r = {"id": str(it.get("id", f"env_{idx:03d}")),
                     "task_type": str(it.get("task_type") or it.get("task") or "unknown"),
                     "gamefile": str(it.get("gamefile") or it.get("id") or ""),
                     "task_description": "", "hard": 0, "soft": 0.0, "n_turns": 0,
                     "agent_ok": False, "fail_reason": f"worker exception: {exc}",
                     "role": role}
            results[idx] = r
            done_ct = sum(1 for x in results if x is not None)
            if done_ct % 10 == 0 or done_ct == n:
                wins = sum(int(x["hard"]) for x in results if x)
                print(f"    [sw rollout] {done_ct}/{n} wins={wins} (role={role})",
                      flush=True)
    if fr_stats["total"]:
        print(f"    [format retries] {fr_stats['total']} retries over "
              f"{fr_stats['steps']} steps (role={role}, "
              f"react_format_retries={react_format_retries})", flush=True)
    return [r for r in results if r is not None]















_QA_CONTRACT = {"slot_first": False, "checklist": False}

_QA_SLOT_FIRST_BLOCK = (
    "## Output Procedure (mandatory)\n"
    "Before the final answer, write exactly these two lines first:\n"
    "slot: <the TYPE of thing the question asks for — one of: person, "
    "work/title, place, date/year, number, organization, other>\n"
    "picked: <the exact candidate span you will submit, copied VERBATIM "
    "from the context>\n"
    "Then the final line:\n"
    "<answer>the picked span</answer>\n"
    "The <answer> tags contain ONLY the picked span — no explanation, no "
    "extra words.\n")

_QA_CHECKLIST_BLOCK = (
    "## Final Self-Check (mandatory, do it silently before submitting)\n"
    "1. The <answer> and </answer> tags are both present and paired.\n"
    "2. The answer inside the tags is non-empty and is the ACTUAL answer "
    "span copied from the context — never a placeholder (never write "
    "'SHORT PHRASE', 'the answer', etc.), never a sentence describing the "
    "answer, never just a symbol.\n"
    "3. The answer matches the slot type the question asks for (e.g. if it "
    "asks for a book title, do not submit an author name).\n"
    "Fix any violation, then submit.\n")


def set_qa_output_contract(slot_first: bool = False,
                           checklist: bool = False) -> None:
    """Implementation of set qa output contract."""
    _QA_CONTRACT["slot_first"] = bool(slot_first)
    _QA_CONTRACT["checklist"] = bool(checklist)


def _qa_contract_suffix(contract: dict | None = None) -> str:
    contract = _QA_CONTRACT if contract is None else contract
    parts = []
    if contract.get("slot_first"):
        parts.append(_QA_SLOT_FIRST_BLOCK)
    if contract.get("checklist"):
        parts.append(_QA_CHECKLIST_BLOCK)
    return "\n".join(parts)


def _searchqa_episode(item: dict, task_id: str, *, skill_fn,
                      skill_prompt_const: str, chat_fn, role: str,
                      pred_dir: str, max_completion_tokens: int,
                      qa_contract: dict | None = None) -> dict:
    from skillopt.envs.searchqa.evaluator import evaluate
    from skillopt.envs.searchqa.rollout import _build_system, _build_user









    question = str(item.get("question") or item.get("task_description") or "")
    context = str(item.get("context") or "")
    gold = list(item.get("answers") or [])
    gamefile = str(item.get("gamefile") or task_id)
    task_type = str(item.get("task_type") or "searchqa")
    result: dict = {
        "id": task_id, "task_type": task_type, "gamefile": gamefile,
        "task_description": question, "hard": 0, "soft": 0.0,
        "n_turns": 0, "agent_ok": True, "fail_reason": "", "role": role,
        "question": question, "context": context, "answers": gold,
    }
    try:
        skill_text = skill_prompt_const
        if skill_fn is not None:
            meta = {"id": task_id, "gamefile": gamefile, "task_type": task_type,
                    "task_description": question}
            skill_text = _build_skill_prompt(skill_fn(meta) or "")
        system = _build_system(skill_text)



        _suffix = _qa_contract_suffix(qa_contract)
        if _suffix:
            system = system.rstrip() + "\n\n" + _suffix
        user = _build_user(question, context)
        response = chat_fn(system=system, user=user,
                           max_completion_tokens=max_completion_tokens,
                           retries=5, stage=f"{role}_rollout",
                           timeout=None)
        response = (response or "").strip()
        ev = evaluate(response, gold)
        result.update({
            "hard": int(ev["em"]), "soft": float(ev["f1"]),
            "em": ev["em"], "f1": ev["f1"], "sub_em": ev["sub_em"],
            "predicted_answer": ev["predicted_answer"],
            "response": response, "n_turns": 1,
            "fail_reason": ("" if ev["em"] >= 1.0 else
                            f"EM=0: predicted {ev['predicted_answer']!r} "
                            f"but expected {gold}"),
        })
        if pred_dir:
            conv_dir = os.path.join(pred_dir, str(task_id))
            os.makedirs(conv_dir, exist_ok=True)
            conv = [
                {"type": "message", "turn": 1, "content": response,
                 "score": float(ev["em"]), "reward": float(ev["em"])},
                {"role": "system", "content": (
                    f"[EVALUATION RESULT]\nQuestion: {question}\n"
                    f"Predicted answer: {ev['predicted_answer']!r}\n"
                    f"Gold answers: {gold!r}\nExact Match: {ev['em']}\n"
                    f"F1: {ev['f1']:.4f}")},
            ]
            with open(os.path.join(conv_dir, "conversation.json"), "w",
                      encoding="utf-8") as f:
                json.dump(conv, f, ensure_ascii=False, indent=2)
            with open(os.path.join(conv_dir, "target_system_prompt.txt"), "w",
                      encoding="utf-8") as f:
                f.write(system)
            with open(os.path.join(conv_dir, "target_user_prompt.txt"), "w",
                      encoding="utf-8") as f:
                f.write(user)
    except Exception as exc:  # noqa: BLE001
        result["agent_ok"] = False
        result["fail_reason"] = f"exception: {exc}"
    return result


def run_searchqa_batch_with_chatfn(
    items: list[dict],
    *,
    skill_fn: Callable[[dict], str] | None = None,
    skill_content: str = "",
    chat_fn: Callable[..., str] | None = None,
    role: str = "student",
    out_root: str = "",
    max_api_workers: int = 16,
    max_completion_tokens: int = 16384,
    result_ids: list[str] | None = None,
    inject_skill: bool = True,
    temperature: float | None = None,
    qa_contract: dict | None = None,
) -> list[dict]:
    """Run searchqa batch with chatfn."""
    import concurrent.futures

    if chat_fn is None:
        chat_fn = _default_chat_fn_factory(role, temperature=temperature)
    skill_prompt_const = _build_skill_prompt(skill_content) if inject_skill else ""
    pred_dir = os.path.join(out_root, "predictions") if out_root else ""
    if pred_dir:
        os.makedirs(pred_dir, exist_ok=True)
    n = len(items)
    safe_result_ids = _validated_result_ids(items, result_ids)
    contract = (dict(_QA_CONTRACT if qa_contract is None else qa_contract)
                if inject_skill else {})
    results: list[dict | None] = [None] * n

    def _one(idx: int):
        item = items[idx]
        tid = safe_result_ids[idx]
        return idx, _searchqa_episode(
            item, tid, skill_fn=(skill_fn if inject_skill else None),
            skill_prompt_const=skill_prompt_const, chat_fn=chat_fn, role=role,
            pred_dir=pred_dir, max_completion_tokens=max_completion_tokens,
            qa_contract=contract)

    workers = max(1, min(int(max_api_workers), n)) if n else 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_one, i): i for i in range(n)}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            try:
                _, r = fut.result()
            except Exception as exc:  # noqa: BLE001
                it = items[idx]
                r = {"id": str(it.get("id", f"item_{idx:04d}")),
                     "task_type": str(it.get("task_type") or "searchqa"),
                     "gamefile": str(it.get("gamefile") or it.get("id") or ""),
                     "task_description": str(it.get("question") or ""),
                     "hard": 0, "soft": 0.0, "n_turns": 0, "agent_ok": False,
                     "fail_reason": f"worker exception: {exc}", "role": role}
            results[idx] = r
            done_ct = sum(1 for x in results if x is not None)
            if done_ct % 25 == 0 or done_ct == n:
                wins = sum(int(x["hard"]) for x in results if x)
                print(f"    [searchqa rollout] {done_ct}/{n} EM={wins} "
                      f"(role={role})", flush=True)
    return [r for r in results if r is not None]









_SB_TASK_TIMEOUT = 600


def _sb_est_tokens(messages: list[dict]) -> int:
    """Cheap prompt-size estimate (chars/3.5) — good enough for budget
    decisions; the backend's own count is the ground truth (the overflow
    clamp below parses it)."""
    return int(sum(len(str(m.get("content") or "")) +
                   len(str(m.get("role") or "")) + 8
                   for m in messages) / 3.5) + 64


def _sb_compact_messages(messages: list[dict], max_completion_tokens: int,
                         total_budget: int = 32768) -> list[dict]:
    """Sb compact messages."""
    if _sb_est_tokens(messages) + max_completion_tokens <= total_budget - 512:
        return messages
    head: list[dict] = []
    rest = list(messages)
    if rest and rest[0].get("role") == "system":
        head.append(rest.pop(0))
    if rest and rest[0].get("role") == "user":
        head.append(rest.pop(0))
    keep: list[dict] = []
    for m in reversed(rest):
        keep.insert(0, m)
        if _sb_est_tokens(head + keep) + max_completion_tokens \
                <= total_budget - 512:
            continue
        keep.pop(0)
        break
    if not keep and rest:
        keep = rest[-1:]
    if len(keep) < len(rest):
        n_drop = len(rest) - len(keep)
        head = head + [{"role": "user", "content":
                        f"[harness note: {n_drop} older repair rounds were "
                        f"omitted to fit the context budget; the most recent "
                        f"feedback follows. Write the COMPLETE corrected "
                        f"script.]"}]
    return head + keep


def _default_messages_fn_factory(role: str, temperature: float | None = None):
    """Default messages fn factory."""
    from skillopt.model import chat_optimizer_messages, chat_target_messages
    fn = chat_optimizer_messages if role == "teacher" else chat_target_messages

    def _call(messages, max_completion_tokens, stage):








        try:
            _resp, _usage = fn(messages, max_completion_tokens=max_completion_tokens,
                               retries=5, stage=stage, temperature=temperature)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if "maximum context length" not in msg:
                raise
            m = re.search(r"maximum context length of (\d+).*?"
                          r"(\d+) tokens from the input", msg, re.DOTALL)
            if m:
                fit = int(m.group(1)) - int(m.group(2)) - 512
            else:
                fit = max_completion_tokens // 2
            fit = max(2048, min(fit, max_completion_tokens))
            _resp, _usage = fn(messages, max_completion_tokens=fit,
                               retries=3, stage=stage + "_clamp",
                               temperature=temperature)

        return _resp if isinstance(_resp, str) else str(_resp or "")

    return _call


def _sb_episode(item: dict, task_id: str, *, skill_fn, skill_prompt_const: str,
                messages_fn, role: str, data_root: str, pred_dir: str,
                max_completion_tokens: int, max_turns: int,
                use_eval_feedback: bool, task_timeout: int) -> dict:
    """Sb episode."""
    import time as _time

    from skillopt.envs.spreadsheetbench.codegen_agent import (
        _build_eval_feedback,
        _build_system,
        _build_user,
        extract_code,
    )
    from skillopt.envs.spreadsheetbench.evaluator import evaluate
    from skillopt.envs.spreadsheetbench.executor import run_generated_code
    from skillopt.envs.spreadsheetbench.rollout import (
        _auto_verify_output,
        _find_test_cases,
    )

    instruction = str(item.get("instruction") or item.get("task_description") or "")
    instruction_type = str(item.get("instruction_type") or "")
    answer_position = str(item.get("answer_position") or "")
    answer_sheet = str(item.get("answer_sheet") or "")
    if answer_position and answer_sheet and "!" not in answer_position:
        answer_position = f"{answer_sheet}!{answer_position}"
    itype_lower = instruction_type.lower()
    task_type = ("cell_level" if "cell" in itype_lower
                 else "sheet_level" if "sheet" in itype_lower else "other")
    gamefile = str(item.get("gamefile") or task_id)
    sp = str(item.get("spreadsheet_path") or f"spreadsheet/{task_id}")
    task_dir = sp if os.path.isabs(sp) else os.path.join(data_root, sp)

    result: dict = {
        "id": task_id, "task_type": task_type, "gamefile": gamefile,
        "task_description": instruction, "hard": 0, "soft": 0.0,
        "n_turns": 0, "agent_ok": True, "fail_reason": "", "role": role,
        "n_cases": 0, "n_pass": 0, "instruction": instruction,
        "instruction_type": instruction_type, "answer_position": answer_position,
        "answer_sheet": answer_sheet, "spreadsheet_path": sp,
    }
    try:
        cases = _find_test_cases(task_dir)
        result["n_cases"] = len(cases)
        if not cases:
            result["agent_ok"] = False
            result["fail_reason"] = "no-test-cases"
            return result

        skill_text = skill_prompt_const
        if skill_fn is not None:
            meta = {"id": task_id, "gamefile": gamefile, "task_type": task_type,
                    "task_description": instruction}
            skill_text = _build_skill_prompt(skill_fn(meta) or "")
        system = _build_system(skill_text)
        first_input = cases[0][1]
        first_gold = cases[0][2]
        task_out = os.path.join(pred_dir, task_id) if pred_dir else ""
        if task_out:
            os.makedirs(task_out, exist_ok=True)
        first_pred = (os.path.join(task_out, f"{cases[0][0]}_pred.xlsx")
                      if task_out else os.path.join(
                          data_root, f"_evomoskill_tmp_{task_id}_pred.xlsx"))
        user = _build_user(instruction, first_input, instruction_type,
                           answer_position)





        _sf = item.get("_student_failure") if role == "teacher" else None
        if _sf and (str(_sf.get("code_tail") or "").strip()
                    or str(_sf.get("fail_reason") or "").strip()):
            user += (
                "\n\n[STUDENT'S FAILED ATTEMPT — teach against THIS, not a "
                "generic solution]\nThe student (a weaker model using the "
                "current skill library) attempted this task and FAILED.\n"
                f"Failure reason: {_sf.get('fail_reason') or 'unknown'}\n"
                "Student's final code (tail):\n```python\n"
                f"{_sf.get('code_tail') or '(no code captured)'}\n```\n"
                "Solve the task correctly, and make your reasoning highlight "
                "the exact assumption the student got wrong.")


        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        conversation: list[dict] = []
        code = ""
        raw = ""
        deadline = _time.time() + task_timeout if task_timeout > 0 else None
        gold_for_feedback = first_gold if use_eval_feedback else ""
        for turn in range(max_turns):
            if deadline is not None and deadline - _time.time() <= 10:
                break




            _ctx_budget = int(os.environ.get("SB_CONTEXT_TOTAL", "0") or 0)
            if _ctx_budget > 0:
                messages = _sb_compact_messages(
                    messages, max_completion_tokens, _ctx_budget)
            raw = messages_fn(messages, max_completion_tokens,
                              f"{role}_rollout") or ""
            code = extract_code(raw)
            conversation.append({"role": "assistant", "content": raw})
            messages.append({"role": "assistant", "content": raw})
            if not code.strip():
                fb = ("No Python code block was found in your response. "
                      "Please return a complete Python script inside a "
                      "```python``` block.")
                messages.append({"role": "user", "content": fb})
                conversation.append({"role": "user", "content": fb})
                continue
            execution_timeout = min(
                120, max(1, int(deadline - _time.time()))) \
                if deadline is not None else 120
            ok, err = run_generated_code(code, first_input, first_pred,
                                         timeout=execution_timeout)
            if ok:
                if gold_for_feedback and answer_position:
                    ev0 = evaluate(first_pred, first_gold, instruction_type,
                                   answer_position)
                    if ev0["ok"]:
                        break
                    verify = _auto_verify_output(first_pred, first_gold,
                                                 answer_position)
                    fb = _build_eval_feedback(verify)
                    messages.append({"role": "user", "content": fb})
                    conversation.append({"role": "user", "content": fb})
                    continue
                break
            fb = (f"The code raised an error during execution:\n\n```\n"
                  f"{err[:3000]}\n```\n\nPlease fix the code and return a "
                  f"complete corrected Python script inside a ```python``` "
                  f"block.")
            messages.append({"role": "user", "content": fb})
            conversation.append({"role": "user", "content": fb})

        result["n_turns"] = len([m for m in conversation
                                 if m.get("role") == "assistant"])
        if not code.strip():
            result["fail_reason"] = "empty-code-block"
            return result


        for no, ip, ap in cases:
            pred_path = (os.path.join(task_out, f"{no}_pred.xlsx") if task_out
                         else os.path.join(
                             data_root, f"_evomoskill_tmp_{task_id}_{no}_pred.xlsx"))
            if not os.path.exists(pred_path):
                if deadline is not None and _time.time() >= deadline:
                    result["fail_reason"] = result["fail_reason"] or "task-timeout"
                    break
                execution_timeout = min(
                    120, max(1, int(deadline - _time.time()))) \
                    if deadline is not None else 120
                ok_exec, err = run_generated_code(
                    code, ip, pred_path, timeout=execution_timeout)
                if not ok_exec:
                    if not result["fail_reason"]:
                        tail = (err.strip().splitlines()[-1][:200]
                                if err.strip() else "unknown")
                        result["fail_reason"] = f"exec-error: {tail}"
                    continue
            if not os.path.exists(pred_path):
                if not result["fail_reason"]:
                    result["fail_reason"] = "output-not-found"
                continue
            try:
                ev = evaluate(pred_path, ap, instruction_type, answer_position)
            except Exception as exc:  # noqa: BLE001
                ev = {"ok": False,
                      "reason": f"eval-exception: {type(exc).__name__}: {exc}"}
            if ev["ok"]:
                result["n_pass"] += 1
            elif not result["fail_reason"]:
                result["fail_reason"] = f"eval-mismatch: {ev['reason'][:200]}"

        n_cases, n_pass = result["n_cases"], result["n_pass"]
        result["soft"] = (n_pass / n_cases) if n_cases else 0.0
        result["hard"] = 1 if (n_cases > 0 and n_pass == n_cases) else 0
        if result["hard"]:
            result["fail_reason"] = ""
        if task_out:
            with open(os.path.join(task_out, "code.py"), "w",
                      encoding="utf-8") as f:
                f.write(code)
            conv = conversation + [{
                "role": "system",
                "content": (f"[POST-EXECUTION VERIFICATION]\n"
                            f"cases passed: {n_pass}/{n_cases}")}]
            with open(os.path.join(task_out, "conversation.json"), "w",
                      encoding="utf-8") as f:
                json.dump(conv, f, ensure_ascii=False, indent=2)
    except Exception as exc:  # noqa: BLE001
        result["agent_ok"] = False
        result["fail_reason"] = f"exception: {exc}"
    return result


def run_spreadsheetbench_batch_with_chatfn(
    items: list[dict],
    *,
    skill_fn: Callable[[dict], str] | None = None,
    skill_content: str = "",
    messages_fn=None,
    role: str = "student",
    data_root: str = "",
    out_root: str = "",
    max_api_workers: int = 16,
    max_completion_tokens: int = 32768,
    result_ids: list[str] | None = None,
    inject_skill: bool = True,
    temperature: float | None = None,
    max_turns: int = 30,
    use_eval_feedback: bool = False,
    task_timeout: int = _SB_TASK_TIMEOUT,
) -> list[dict]:
    """Run spreadsheetbench batch with chatfn."""
    import concurrent.futures

    if messages_fn is None:
        messages_fn = _default_messages_fn_factory(role, temperature=temperature)
    skill_prompt_const = _build_skill_prompt(skill_content) if inject_skill else ""
    pred_dir = os.path.join(out_root, "predictions") if out_root else ""
    if pred_dir:
        os.makedirs(pred_dir, exist_ok=True)
    n = len(items)
    safe_result_ids = _validated_result_ids(items, result_ids)
    results: list[dict | None] = [None] * n

    def _one(idx: int):
        item = items[idx]
        tid = safe_result_ids[idx]
        return idx, _sb_episode(
            item, tid, skill_fn=(skill_fn if inject_skill else None),
            skill_prompt_const=skill_prompt_const, messages_fn=messages_fn,
            role=role, data_root=data_root, pred_dir=pred_dir,
            max_completion_tokens=max_completion_tokens, max_turns=max_turns,
            use_eval_feedback=use_eval_feedback, task_timeout=task_timeout)

    workers = max(1, min(int(max_api_workers), n)) if n else 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_one, i): i for i in range(n)}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            try:
                _, r = fut.result()
            except Exception as exc:  # noqa: BLE001
                it = items[idx]
                r = {"id": str(it.get("id", f"item_{idx:04d}")),
                     "task_type": "other",
                     "gamefile": str(it.get("gamefile") or it.get("id") or ""),
                     "task_description": str(it.get("instruction") or ""),
                     "hard": 0, "soft": 0.0, "n_turns": 0, "agent_ok": False,
                     "fail_reason": f"worker exception: {exc}", "role": role}
            results[idx] = r
            done_ct = sum(1 for x in results if x is not None)
            if done_ct % 10 == 0 or done_ct == n:
                wins = sum(int(x["hard"]) for x in results if x)
                print(f"    [sb rollout] {done_ct}/{n} wins={wins} (role={role})",
                      flush=True)
    return [r for r in results if r is not None]








REACT_RETRY_SUFFIX = (
    "\nYour previous reply did not contain a valid action. Reply again with "
    "exactly one line: <action>YOUR_ACTION</action>. Only admissible actions.")

_RETRY_STATS_LOCK = threading.Lock()


def _react_call_with_retry(chat_fn, *, system: str, user: str,
                           max_completion_tokens: int, retries: int,
                           stage: str, timeout, format_retries: int):
    """Implementation of react call with retry."""
    n = 0
    response = chat_fn(system=system, user=user,
                       max_completion_tokens=max_completion_tokens,
                       retries=retries, stage=stage, timeout=timeout)
    response = (response or "").strip()
    while (format_retries and n < format_retries
           and (not response or _extract_action(response) is None)):
        n += 1
        response = chat_fn(system=system, user=user + REACT_RETRY_SUFFIX,
                           max_completion_tokens=max_completion_tokens,
                           retries=retries, stage=stage, timeout=timeout)
        response = (response or "").strip()
    return response, n


def _default_chat_fn_factory(role: str, temperature: float | None = None) -> Callable:
    """Implementation of default chat fn factory."""
    if role == "teacher":
        def _t(system, user, max_completion_tokens, retries=5, stage="teacher_rollout",
               timeout=None, **_):
            resp, _ = chat_optimizer(system=system, user=user,
                                     max_completion_tokens=max_completion_tokens,
                                     retries=retries, stage=stage)
            return resp or ""
        return _t

    def _s(system, user, max_completion_tokens, retries=5, stage="rollout",
           timeout=None, **_):
        resp, _ = chat_target(system=system, user=user,
                              max_completion_tokens=max_completion_tokens,
                              retries=retries, stage=stage, timeout=timeout,
                              temperature=temperature)
        return resp or ""
    return _s


def run_alfworld_batch_with_chatfn(
    env_manager,
    *,
    skill_fn: Callable[[dict], str] | None = None,
    skill_content: str = "",
    chat_fn: Callable[..., str] | None = None,
    role: str = "student",
    max_steps: int = 50,
    out_root: str = "",
    max_api_workers: int = 32,
    max_completion_tokens: int = 16384,
    result_ids: list[str] | None = None,
    inject_skill: bool = True,
    temperature: float | None = None,
    react_format_retries: int = 0,
) -> list[dict]:
    """Run alfworld batch with chatfn."""
    import concurrent.futures

    if chat_fn is None:
        chat_fn = _default_chat_fn_factory(role, temperature=temperature)

    skill_prompt_const = _build_skill_prompt(skill_content) if inject_skill else ""
    obs, infos = env_manager.reset({})
    env_num = len(obs["text"])
    safe_result_ids = _validated_slot_ids(result_ids, env_num)
    env_dones = [False] * env_num
    overall_success = [False] * env_num




    best_goal_rate = [0.0] * env_num

    env_meta: list[dict] = []
    for i in range(env_num):
        gamefile = infos[i].get("extra.gamefile", "") if isinstance(infos[i], dict) else ""
        task_type = _get_task_type(gamefile)
        task_desc = ""
        anchor_text = obs["anchor"][i] if "anchor" in obs else ""
        ts = anchor_text.find("Your task is to: ")
        if ts != -1:
            task_desc = anchor_text[ts + len("Your task is to: "):].strip()
        env_meta.append({"gamefile": gamefile, "task_type": task_type,
                         "task_description": task_desc})

    if skill_fn is not None and inject_skill and max_steps > 0:
        skill_prompts = [_build_skill_prompt(skill_fn(env_meta[i]) or "") for i in range(env_num)]
    else:
        skill_prompts = [skill_prompt_const] * env_num

    conversations: list[list[dict]] = [[] for _ in range(env_num)]
    fr_stats = {"total": 0, "steps": 0}

    for step_idx in range(max_steps):
        if all(env_dones):
            break
        active_indices = [i for i in range(env_num) if not env_dones[i]]
        prompts: dict[int, str] = {}
        for i in active_indices:
            prompt = obs["text"][i]
            if skill_prompts[i]:
                prompt = skill_prompts[i] + "\n" + prompt
            prompts[i] = prompt

        actions = ["None"] * env_num
        fr_stats = {"total": 0, "steps": 0}

        def call_api(idx):
            try:
                response, n_re = _react_call_with_retry(
                    chat_fn, system=ALF_ACTOR_SYSTEM, user=prompts[idx],
                    max_completion_tokens=max_completion_tokens,
                    retries=5, stage=f"{role}_rollout", timeout=None,
                    format_retries=react_format_retries)
                if n_re:
                    with _RETRY_STATS_LOCK:
                        fr_stats["total"] += n_re
                        fr_stats["steps"] += 1
                if not response:
                    return idx, ".dim empty model response\n<action>look</action>"
                if _extract_action(response) is None:
                    return idx, ".dim missing action tag\n<action>look</action>"
                return idx, response
            except Exception:
                return idx, ".dim error\n<action>look</action>"

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_api_workers)
        try:
            futures = {executor.submit(call_api, i): i for i in active_indices}
            pending = set(futures)
            while pending:
                done, _ = concurrent.futures.wait(
                    pending, timeout=5,
                    return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    pending.remove(future)
                    try:
                        idx, response = future.result()
                    except Exception:
                        idx = futures[future]
                        response = ".dim error\n<action>look</action>"
                    actions[idx] = response
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        model_responses = {i: actions[i] for i in active_indices}
        obs, rewards, dones, infos = env_manager.step(actions)
        for i in active_indices:
            conversations[i].append({
                "step": step_idx,
                "action": _extract_action(model_responses[i]),
                "reasoning": _extract_think(model_responses[i]),
                "model_response": model_responses[i],
                "env_feedback": obs["anchor"][i] if "anchor" in obs else "",
                "reward": float(rewards[i]),
                "done": bool(dones[i]),
            })
        for i in range(env_num):
            if env_dones[i]:
                continue
            try:
                grate = float(infos[i].get("goal_condition_success_rate", 0.0)
                              if isinstance(infos[i], dict) else 0.0)
            except Exception:  # noqa: BLE001
                grate = 0.0
            if grate > best_goal_rate[i]:
                best_goal_rate[i] = grate
            if dones[i]:
                env_dones[i] = True
                overall_success[i] = bool(infos[i].get("won", False))

    results: list[dict] = []
    if fr_stats["total"]:
        print(f"    [format retries] {fr_stats['total']} retries over "
              f"{fr_stats['steps']} steps (role={role}, "
              f"react_format_retries={react_format_retries})", flush=True)
    pred_dir = os.path.join(out_root, "predictions") if out_root else ""
    if pred_dir:
        os.makedirs(pred_dir, exist_ok=True)
    for i in range(env_num):
        won = overall_success[i]
        task_id = safe_result_ids[i]
        fail_reason = "" if won else (
            f"Timeout after {max_steps} steps" if not env_dones[i]
            else "Episode ended without completing the task")
        results.append({
            "id": task_id, "hard": 1 if won else 0, "soft": 1.0 if won else best_goal_rate[i],
            "n_turns": len(conversations[i]), "fail_reason": fail_reason,
            "agent_ok": True, "task_type": env_meta[i]["task_type"],
            "gamefile": env_meta[i]["gamefile"],
            "task_description": env_meta[i]["task_description"],
            "role": role,
        })
        if pred_dir:
            conv_dir = os.path.join(pred_dir, task_id)
            os.makedirs(conv_dir, exist_ok=True)
            with open(os.path.join(conv_dir, "conversation.json"), "w",
                      encoding="utf-8") as f:
                json.dump(conversations[i], f, ensure_ascii=False, indent=2)
    return results




def _resolve_alfworld_gamefile(gamefile) -> str:
    path = os.path.expanduser(str(gamefile))
    if not os.path.isabs(path):
        data_root = os.environ.get("ALFWORLD_DATA", "")
        if not data_root:
            raise RuntimeError(
                "ALFWORLD_DATA must be set when split manifests use relative gamefiles")
        path = os.path.join(os.path.expanduser(data_root), path)
    return os.path.realpath(path)


def rollout_on_env(env_manager, items, *, library, router, cfg, out_dir,
                   inject_skill: bool = True, role: str = "student",
                   subset_gamefiles: "list[str] | None" = None,
                   temperature: float | None = None,
                   library_overrides: "dict[str, Any] | None" = None):
    """Implementation of rollout on env."""
    is_alfworld = getattr(cfg, "bench", "alfworld") == "alfworld"

    def _gamefile_key(gamefile) -> str:
        if is_alfworld:
            return _resolve_alfworld_gamefile(gamefile)
        return os.path.realpath(str(gamefile))

    if is_alfworld and subset_gamefiles is not None:
        subset_gamefiles = [_resolve_alfworld_gamefile(g) for g in subset_gamefiles]
    if subset_gamefiles is not None and os.environ.get("EVOMOSKILL_SUBSET_FORCE"):


        pass
    elif subset_gamefiles is not None:






        _env_slots = None
        _envs = getattr(env_manager, "envs", None)
        _workers = getattr(_envs, "workers", None) if _envs is not None else None
        if _workers is not None:
            try:
                _env_slots = len(_workers)
            except Exception:  # noqa: BLE001
                _env_slots = None
        if (_env_slots is not None and len(subset_gamefiles) == _env_slots
                and len(subset_gamefiles) == len(items)
                and {_gamefile_key(it.get("gamefile")) for it in items}
                    == {_gamefile_key(g) for g in subset_gamefiles}):



            subset_gamefiles = None

    rlog = []



    ov_by_gamefile: dict[str, Any] = {}
    if library_overrides:
        _id2lib = {str(k): v for k, v in library_overrides.items()}
        for it in items:
            _ov = _id2lib.get(str(it.get("id")))
            if _ov is not None:
                ov_by_gamefile[_gamefile_key(it.get("gamefile"))] = _ov

    def _lib_for(meta: dict):
        if ov_by_gamefile:
            _ov = ov_by_gamefile.get(_gamefile_key(meta.get("gamefile")))
            if _ov is not None:
                return _ov
        return library

    def skill_fn(meta: dict) -> str:
        goal = str(meta.get("task_description") or "")
        lib = _lib_for(meta)





        if getattr(cfg, "bench", "alfworld") == "searchqa" \
                and getattr(cfg, "qa_section_inject", False):
            fam = str(meta.get("task_type") or "")
            rlog.append({"task_id": str(meta.get("gamefile") or ""),
                         "routed_id": f"section:{fam}" if fam else "section:",
                         "goal": goal[:120], "lane": "qa_family_section"})
            return lib.context_for_qa(fam)
        rid = router.route_top1(goal, lib, cfg, log_entry=rlog,
                                task_type=meta.get("task_type"),
                                task_id=meta.get("gamefile"))





        if getattr(cfg, "bench", "alfworld") == "searchqa" \
                and getattr(cfg, "qa_precedents", False):
            return lib.context_for_qa_v5(rid, str(meta.get("task_type") or ""))
        return lib.context_for(rid)




    if getattr(cfg, "bench", "alfworld") == "scienceworld":
        sel = list(items)
        if subset_gamefiles is not None:
            wanted = {str(g) for g in subset_gamefiles}
            sel = [it for it in items
                   if str(it.get("gamefile") or "") in wanted
                   or str(it.get("id") or "") in wanted]
        res = run_scienceworld_batch_with_chatfn(
            sel, skill_fn=(skill_fn if inject_skill else None), role=role,
            max_steps=cfg.max_steps, out_root=out_dir,
            max_api_workers=min(cfg.max_api_workers, max(1, len(sel))),
            max_completion_tokens=cfg.target_max_tokens,
            result_ids=[str(it["id"]) for it in sel], inject_skill=inject_skill,
            temperature=temperature,
            react_format_retries=int(getattr(cfg, "react_format_retries", 0) or 0),
            history_length=int(getattr(cfg, "history_length", 2)),
            step_limit=int(getattr(cfg, "sw_step_limit", 100)),
            max_valid=int(getattr(cfg, "sw_max_valid_actions", 20)))
        by_gf = {str(r.get("gamefile") or r.get("id")): r for r in res}
        for rl in rlog:
            hit = by_gf.get(str(rl.get("task_id")))
            if hit is not None:
                hit["routed_id"] = rl["routed_id"]
        return res


    if getattr(cfg, "bench", "alfworld") == "searchqa":
        sel = list(items)
        if subset_gamefiles is not None:
            wanted = {str(g) for g in subset_gamefiles}
            sel = [it for it in items
                   if str(it.get("gamefile") or "") in wanted
                   or str(it.get("id") or "") in wanted]
        res = run_searchqa_batch_with_chatfn(
            sel, skill_fn=(skill_fn if inject_skill else None), role=role,
            out_root=out_dir,
            max_api_workers=min(cfg.max_api_workers, max(1, len(sel))),
            max_completion_tokens=cfg.target_max_tokens,
            result_ids=[str(it["id"]) for it in sel], inject_skill=inject_skill,
            temperature=temperature)
        by_gf = {str(r.get("gamefile") or r.get("id")): r for r in res}
        for rl in rlog:
            hit = by_gf.get(str(rl.get("task_id")))
            if hit is not None:
                hit["routed_id"] = rl["routed_id"]
        return res


    if getattr(cfg, "bench", "alfworld") == "spreadsheetbench":
        sel = list(items)
        if subset_gamefiles is not None:
            wanted = {str(g) for g in subset_gamefiles}
            sel = [it for it in items
                   if str(it.get("gamefile") or "") in wanted
                   or str(it.get("id") or "") in wanted]
        res = run_spreadsheetbench_batch_with_chatfn(
            sel, skill_fn=(skill_fn if inject_skill else None), role=role,
            data_root=str(getattr(cfg, "sb_data_root", "") or ""),
            out_root=out_dir,
            max_api_workers=min(cfg.max_api_workers, max(1, len(sel))),
            max_completion_tokens=cfg.target_max_tokens,
            result_ids=[str(it["id"]) for it in sel], inject_skill=inject_skill,
            temperature=temperature,
            max_turns=int(getattr(cfg, "sb_max_turns", 30)),

            use_eval_feedback=False)
        by_gf = {str(r.get("gamefile") or r.get("id")): r for r in res}
        for rl in rlog:
            hit = by_gf.get(str(rl.get("task_id")))
            if hit is not None:
                hit["routed_id"] = rl["routed_id"]
        return res

    if subset_gamefiles is not None:
        wanted = [_gamefile_key(g) for g in subset_gamefiles]


        res = _run_alfworld_batch_subset(
            env_manager, wanted, skill_fn=(skill_fn if inject_skill else None),
            role=role, max_steps=cfg.max_steps, out_dir=out_dir,
            max_api_workers=min(cfg.max_api_workers, max(1, len(wanted))),
            max_completion_tokens=cfg.target_max_tokens,
            result_ids=[str(it["id"]) for it in items], inject_skill=inject_skill,
            temperature=temperature,
            react_format_retries=int(getattr(cfg, "react_format_retries", 0) or 0))
        by_gf = {os.path.realpath(str(r.get("gamefile"))): r for r in res}
        out = []
        for it, g in zip(items, subset_gamefiles):
            hit = by_gf.get(_gamefile_key(g))
            if hit is None:
                raise RuntimeError(
                    f"rollout_on_env(subset): no result for gamefile {g}")
            out.append(hit)
        by_gf_log = {str(r.get("gamefile")): r for r in res}
        for rl in rlog:
            hit = by_gf_log.get(str(rl.get("task_id")))
            if hit is not None:
                hit["routed_id"] = rl["routed_id"]
        return out

    rids = [str(it["id"]) for it in items]
    res = run_alfworld_batch_with_chatfn(
        env_manager, skill_fn=(skill_fn if inject_skill else None),
        skill_content="", role=role, max_steps=cfg.max_steps,
        out_root=out_dir, max_api_workers=min(cfg.max_api_workers, len(items)),
        max_completion_tokens=cfg.target_max_tokens, result_ids=rids,
        inject_skill=inject_skill, temperature=temperature,
        react_format_retries=int(getattr(cfg, "react_format_retries", 0) or 0))


    by_gf = {str(r.get("gamefile")): r for r in res}
    for rl in rlog:
        hit = by_gf.get(str(rl.get("task_id")))
        if hit is not None:
            hit["routed_id"] = rl["routed_id"]
    return res


def _run_alfworld_batch_subset(
    env_manager,
    wanted_gamefiles: list[str],
    *,
    skill_fn=None,
    role: str = "student",
    max_steps: int = 50,
    out_dir: str,
    max_api_workers: int = 32,
    max_completion_tokens: int = 16384,
    result_ids=None,
    inject_skill: bool = True,
    temperature: float | None = None,
    react_format_retries: int = 0,
) -> list[dict]:
    """Implementation of run alfworld batch subset."""
    import concurrent.futures
    fr_stats = {"total": 0, "steps": 0}

    def _chat(system, user, max_completion_tokens, retries=5, stage="rollout", timeout=None):
        fn = chat_optimizer if role == "teacher" else chat_target
        resp, _ = fn(system=system, user=user, max_completion_tokens=max_completion_tokens,
                     retries=retries, stage=stage, timeout=timeout,
                     temperature=(None if role == "teacher" else temperature))
        return resp or ""

    wanted = [os.path.realpath(g) for g in wanted_gamefiles]
    safe_result_ids = _validated_slot_ids(result_ids, len(wanted))
    remaining = {g: i for i, g in enumerate(wanted)}
    results: list[dict | None] = [None] * len(wanted)
    pred_dir = os.path.join(out_dir, "predictions") if out_dir else ""
    if pred_dir:
        os.makedirs(pred_dir, exist_ok=True)

    round_no = 0
    while remaining:
        round_no += 1
        obs, infos = env_manager.reset({})
        env_num = len(obs["text"])
        env_dones = [False] * env_num
        slot_of: list[int | None] = []
        conversations: list[list[dict]] = []
        best_goal_rate = [0.0] * env_num
        overall_success = [False] * env_num
        env_meta: list[dict] = []

        for i in range(env_num):
            gamefile = infos[i].get("extra.gamefile", "") if isinstance(infos[i], dict) else ""
            gf_real = os.path.realpath(str(gamefile))
            slot = remaining.pop(gf_real, None)
            slot_of.append(slot)
            task_type = _get_task_type(gamefile)
            task_desc = ""
            anchor_text = obs["anchor"][i] if "anchor" in obs else ""
            ts = anchor_text.find("Your task is to: ")
            if ts != -1:
                task_desc = anchor_text[ts + len("Your task is to: "):].strip()
            env_meta.append({"gamefile": gamefile, "task_type": task_type,
                             "task_description": task_desc})
            conversations.append([])

        if skill_fn is not None and inject_skill:
            skill_prompts = [
                _build_skill_prompt(skill_fn(env_meta[i]) or "") if slot_of[i] is not None else ""
                for i in range(env_num)]
        else:
            skill_prompts = [""] * env_num

        for step_idx in range(max_steps):
            live = [i for i in range(env_num) if not env_dones[i]]
            if not live:
                break
            if not any(slot_of[i] is not None for i in live):



                burn = ["<action>look</action>"] * env_num
                obs, rewards, dones, infos = env_manager.step(burn)
                for i in live:
                    if dones[i]:
                        env_dones[i] = True
                break
            prompts: dict[int, str] = {}
            for i in live:
                if slot_of[i] is None:
                    continue
                prompt = obs["text"][i]
                if skill_prompts[i]:
                    prompt = skill_prompts[i] + "\n" + prompt
                prompts[i] = prompt

            actions = ["<action>look</action>"] * env_num

            def call_api(idx):
                try:
                    response, n_re = _react_call_with_retry(
                        _chat, system=ALF_ACTOR_SYSTEM, user=prompts[idx],
                        max_completion_tokens=max_completion_tokens,
                        retries=5, stage=f"{role}_rollout", timeout=None,
                        format_retries=react_format_retries)
                    if n_re:
                        with _RETRY_STATS_LOCK:
                            fr_stats["total"] += n_re
                            fr_stats["steps"] += 1
                    if not response:
                        return idx, ".dim empty model response\n<action>look</action>"
                    if _extract_action(response) is None:
                        return idx, ".dim missing action tag\n<action>look</action>"
                    return idx, response
                except Exception:
                    return idx, ".dim error\n<action>look</action>"

            if prompts:
                executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_api_workers)
                try:
                    futures = {executor.submit(call_api, i): i for i in prompts}
                    pending = set(futures)
                    while pending:
                        done, _ = concurrent.futures.wait(
                            pending, timeout=5,
                            return_when=concurrent.futures.FIRST_COMPLETED)
                        for future in done:
                            pending.remove(future)
                            try:
                                idx, response = future.result()
                            except Exception:
                                idx = futures[future]
                                response = ".dim error\n<action>look</action>"
                            actions[idx] = response
                finally:
                    executor.shutdown(wait=False, cancel_futures=True)

            model_responses = {i: actions[i] for i in live}
            obs, rewards, dones, infos = env_manager.step(actions)
            for i in live:
                if dones[i]:
                    env_dones[i] = True







                    overall_success[i] = bool(infos[i].get("won", False))
            for i in live:
                if slot_of[i] is not None:
                    conversations[i].append({
                        "step": step_idx,
                        "action": _extract_action(model_responses[i]),
                        "reasoning": _extract_think(model_responses[i]),
                        "model_response": model_responses[i],
                        "env_feedback": obs["anchor"][i] if "anchor" in obs else "",
                        "reward": float(rewards[i]),
                        "done": bool(dones[i]),
                    })
                try:
                    grate = float(infos[i].get("goal_condition_success_rate", 0.0)
                                  if isinstance(infos[i], dict) else 0.0)
                except Exception:  # noqa: BLE001
                    grate = 0.0
                if grate > best_goal_rate[i]:
                    best_goal_rate[i] = grate

        for i in range(env_num):
            slot = slot_of[i]
            if slot is None:
                continue
            won = overall_success[i]
            task_id = safe_result_ids[slot]
            fail_reason = "" if won else (
                f"Timeout after {max_steps} steps" if not env_dones[i]
                else "Episode ended without completing the task")
            results[slot] = {
                "id": task_id, "hard": 1 if won else 0,
                "soft": 1.0 if won else best_goal_rate[i],
                "n_turns": len(conversations[i]), "fail_reason": fail_reason,
                "agent_ok": True, "task_type": env_meta[i]["task_type"],
                "gamefile": env_meta[i]["gamefile"],
                "task_description": env_meta[i]["task_description"],
                "role": role,
            }
            if pred_dir:
                conv_dir = os.path.join(pred_dir, task_id)
                os.makedirs(conv_dir, exist_ok=True)
                with open(os.path.join(conv_dir, "conversation.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(conversations[i], f, ensure_ascii=False, indent=2)


        if round_no > 3:
            missing = [g for g in wanted if results[wanted.index(g)] is None]
            raise RuntimeError(
                f"rollout_on_env(subset): env never served gamefiles {missing}")

    if fr_stats["total"]:
        print(f"    [format retries] {fr_stats['total']} retries over "
              f"{fr_stats['steps']} steps (role={role}, subset path, "
              f"react_format_retries={react_format_retries})", flush=True)
    return [r for r in results if r is not None]


def _eval_dataset_for(gamefile: str) -> str:
    p = str(gamefile or "")
    return "eval_in_distribution" if "/valid_seen/" in p else "eval_out_of_distribution"


def build_env_for_items(items: list[dict], chunk_size: int, seed: int,
                        history_length: int = 2):
    from .bench import is_qa, is_scienceworld
    if is_scienceworld():


        return SWEnvPlaceholder(items[:chunk_size])
    if is_qa():

        return SWEnvPlaceholder(items[:chunk_size])
    from .bench import is_spreadsheetbench
    if is_spreadsheetbench():

        return SWEnvPlaceholder(items[:chunk_size])
    gamefiles = [_resolve_alfworld_gamefile(it["gamefile"])
                 for it in items[:chunk_size]]
    eval_dataset = _eval_dataset_for(gamefiles[0]) if gamefiles else "eval_out_of_distribution"
    is_train = "/train/" in (gamefiles[0] if gamefiles else "")
    return build_alfworld_env(
        env_num=len(gamefiles), eval_dataset=eval_dataset, seed=seed,
        is_train=is_train, specific_gamefiles=gamefiles,
        history_length=history_length,
    )


def close_env(env_manager) -> None:
    close = getattr(env_manager, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass




def student_rollout(items: list[dict], *, library, router, cfg, out_dir,
                    workers: int | None = None) -> list[dict]:
    """Run the frozen student with the current library (shared + top-1 routed).

    Builds a per-env ``skill_fn`` that asks the router for the top-1 routed
    expert per task, then injects ``shared + routed`` (§3.2). Returns rollout
    results with task_type/task_description set.
    """
    workers = workers or cfg.workers
    os.makedirs(out_dir, exist_ok=True)
    all_results: list[dict] = []
    n = len(items)
    chunk = max(1, min(workers, n))
    routing_log: list[dict] = []

    def skill_fn(meta: dict) -> str:
        goal = str(meta.get("task_description") or "")
        rid = router.route_top1(goal, library, cfg, log_entry=routing_log,
                                task_type=meta.get("task_type"),
                                task_id=meta.get("gamefile"))
        return library.context_for(rid)

    if getattr(cfg, "bench", "alfworld") == "scienceworld":
        for start in range(0, n, chunk):
            sub = items[start:start + chunk]
            res = run_scienceworld_batch_with_chatfn(
                sub, skill_fn=skill_fn, role="student",
                max_steps=cfg.max_steps, out_root=out_dir,
                max_api_workers=min(cfg.max_api_workers, len(sub)),
                max_completion_tokens=cfg.target_max_tokens,
                result_ids=[str(it["id"]) for it in sub],
                react_format_retries=int(getattr(cfg, "react_format_retries", 0) or 0),
                history_length=int(getattr(cfg, "history_length", 2)),
                step_limit=int(getattr(cfg, "sw_step_limit", 100)),
                max_valid=int(getattr(cfg, "sw_max_valid_actions", 20)))
            all_results.extend(res)
            print(f"    [student rollout] {min(start + chunk, n)}/{n}  "
                  f"wins={sum(int(r['hard']) for r in all_results)}", flush=True)
        by_gf = {str(r.get("gamefile")): r for r in all_results}
        for rl in routing_log:
            hit = by_gf.get(str(rl.get("task_id")))
            if hit is not None:
                hit["routed_id"] = rl["routed_id"]
        return all_results

    if getattr(cfg, "bench", "alfworld") == "searchqa":
        res = run_searchqa_batch_with_chatfn(
            items, skill_fn=skill_fn, role="student", out_root=out_dir,
            max_api_workers=min(cfg.max_api_workers, max(1, n)),
            max_completion_tokens=cfg.target_max_tokens,
            result_ids=[str(it["id"]) for it in items])
        by_gf = {str(r.get("gamefile")): r for r in res}
        for rl in routing_log:
            hit = by_gf.get(str(rl.get("task_id")))
            if hit is not None:
                hit["routed_id"] = rl["routed_id"]
        print(f"    [student rollout] {n}/{n}  "
              f"wins={sum(int(r['hard']) for r in res)}", flush=True)
        return res

    if getattr(cfg, "bench", "alfworld") == "spreadsheetbench":
        res = run_spreadsheetbench_batch_with_chatfn(
            items, skill_fn=skill_fn, role="student",
            data_root=str(getattr(cfg, "sb_data_root", "") or ""),
            out_root=out_dir,
            max_api_workers=min(cfg.max_api_workers, max(1, n)),
            max_completion_tokens=cfg.target_max_tokens,
            result_ids=[str(it["id"]) for it in items],
            max_turns=int(getattr(cfg, "sb_max_turns", 30)),


            use_eval_feedback=bool(getattr(cfg, "sb_use_eval_feedback", True)))
        by_gf = {str(r.get("gamefile")): r for r in res}
        for rl in routing_log:
            hit = by_gf.get(str(rl.get("task_id")))
            if hit is not None:
                hit["routed_id"] = rl["routed_id"]
        print(f"    [student rollout] {n}/{n}  "
              f"wins={sum(int(r['hard']) for r in res)}", flush=True)
        return res

    for start in range(0, n, chunk):
        sub = items[start:start + chunk]
        cs = len(sub)
        result_ids = [str(it["id"]) for it in sub]
        env_manager = build_env_for_items(
            sub, cs, cfg.seed + start,
            history_length=int(getattr(cfg, "history_length", 2)))
        try:
            res = run_alfworld_batch_with_chatfn(
                env_manager, skill_fn=skill_fn, role="student",
                max_steps=cfg.max_steps, out_root=out_dir,
                max_api_workers=min(cfg.max_api_workers, cs),
                max_completion_tokens=cfg.target_max_tokens, result_ids=result_ids,
                react_format_retries=int(getattr(cfg, "react_format_retries", 0) or 0),
            )
        finally:
            close_env(env_manager)
        all_results.extend(res)
        done = min(start + chunk, n)
        print(f"    [student rollout] {done}/{n}  wins={sum(int(r['hard']) for r in all_results)}",
              flush=True)






    by_gf = {str(r.get("gamefile")): r for r in all_results}
    for rl in routing_log:
        hit = by_gf.get(str(rl.get("task_id")))
        if hit is not None:
            hit["routed_id"] = rl["routed_id"]
    return all_results




def teacher_rollout(items: list[dict], *, cfg, out_dir,
                    workers: int | None = None,
                    inject_skill: bool = False,
                    skill_fn=None) -> list[dict]:
    """Run the strong teacher (gpt-5.4) as a real ALF actor on the same tasks.

    Produces a teacher trajectory for analyzer contrast. ``inject_skill`` False
    by default (pure teacher demonstration); can inject shared-only if desired.
    This is the path used when no human reference plan is available, so the
    system generalizes (§4.1 'run teacher rollout when necessary').
    """
    workers = workers or cfg.workers
    os.makedirs(out_dir, exist_ok=True)
    all_results: list[dict] = []
    n = len(items)
    chunk = max(1, min(workers, n))
    if getattr(cfg, "bench", "alfworld") == "scienceworld":
        for start in range(0, n, chunk):
            sub = items[start:start + chunk]
            res = run_scienceworld_batch_with_chatfn(
                sub, skill_fn=skill_fn, role="teacher",
                inject_skill=inject_skill, max_steps=cfg.teacher_rollout_max_steps,
                out_root=out_dir,
                max_api_workers=min(cfg.max_api_workers, len(sub)),
                max_completion_tokens=cfg.optimizer_max_tokens,
                result_ids=[str(it["id"]) for it in sub],
                react_format_retries=int(getattr(cfg, "react_format_retries", 0) or 0),
                history_length=int(getattr(cfg, "history_length", 2)),
                step_limit=int(getattr(cfg, "sw_step_limit", 100)),
                max_valid=int(getattr(cfg, "sw_max_valid_actions", 20)))
            all_results.extend(res)
            print(f"    [teacher rollout] {min(start + chunk, n)}/{n}  "
                  f"wins={sum(int(r['hard']) for r in all_results)}", flush=True)
        return all_results
    if getattr(cfg, "bench", "alfworld") == "searchqa":
        res = run_searchqa_batch_with_chatfn(
            items, skill_fn=skill_fn, role="teacher",
            inject_skill=inject_skill, out_root=out_dir,
            max_api_workers=min(cfg.max_api_workers, max(1, n)),
            max_completion_tokens=cfg.optimizer_max_tokens,
            result_ids=[str(it["id"]) for it in items])
        print(f"    [teacher rollout] {n}/{n}  "
              f"wins={sum(int(r['hard']) for r in res)}", flush=True)
        return res
    if getattr(cfg, "bench", "alfworld") == "spreadsheetbench":
        res = run_spreadsheetbench_batch_with_chatfn(
            items, skill_fn=skill_fn, role="teacher",
            inject_skill=inject_skill,
            data_root=str(getattr(cfg, "sb_data_root", "") or ""),
            out_root=out_dir,
            max_api_workers=min(cfg.max_api_workers, max(1, n)),
            max_completion_tokens=cfg.optimizer_max_tokens,
            result_ids=[str(it["id"]) for it in items],
            max_turns=int(getattr(cfg, "sb_max_turns", 30)),
            use_eval_feedback=bool(getattr(cfg, "sb_use_eval_feedback", True)))
        print(f"    [teacher rollout] {n}/{n}  "
              f"wins={sum(int(r['hard']) for r in res)}", flush=True)
        return res
    for start in range(0, n, chunk):
        sub = items[start:start + chunk]
        cs = len(sub)
        result_ids = [str(it["id"]) for it in sub]
        env_manager = build_env_for_items(
            sub, cs, cfg.seed + start,
            history_length=int(getattr(cfg, "history_length", 2)))
        try:
            res = run_alfworld_batch_with_chatfn(
                env_manager, skill_fn=skill_fn, role="teacher",
                inject_skill=inject_skill, max_steps=cfg.teacher_rollout_max_steps,
                out_root=out_dir, max_api_workers=min(cfg.max_api_workers, cs),
                max_completion_tokens=cfg.optimizer_max_tokens, result_ids=result_ids,
                react_format_retries=int(getattr(cfg, "react_format_retries", 0) or 0),
            )
        finally:
            close_env(env_manager)
        all_results.extend(res)
        done = min(start + chunk, n)
        print(f"    [teacher rollout] {done}/{n}  wins={sum(int(r['hard']) for r in all_results)}",
              flush=True)
    return all_results




def teacher_progress_signature(conv, family: str, goal: str) -> dict:
    """Implementation of teacher progress signature."""
    from .attribution import CAUSAL_PATTERNS, _obj_matches, extract_targets, norm_family
    fam = norm_family(family)
    targets = extract_targets(goal or "", fam) if goal else []
    took = causal = False
    n = 0
    for m in conv or []:
        if not isinstance(m, dict):
            continue
        a = str(m.get("action") or "").strip().lower()
        if not a:
            continue
        n += 1
        if a.startswith("take "):
            obj = a[5:].split(" from ")[0].strip()
            if not targets or _obj_matches(obj, targets):
                took = True
        for pat in CAUSAL_PATTERNS.get(fam) or []:
            mm = re.search(pat, a)
            if mm:
                obj = mm.groupdict().get("obj", "")
                if not targets or not obj or _obj_matches(obj, targets):
                    causal = True
    return {"took_target": bool(took), "causal_emitted": bool(causal),
            "n_actions": n}


def run_teacher_rollouts(
    failed_tasks: list[dict],
    cfg,
    cache_dir: str,
    max_per_family: int = 5,
    *,
    seed_offset: int = 0,
    meta_out: "dict | None" = None,
) -> dict[str, list[dict]]:
    """Implementation of run teacher rollouts."""
    if not failed_tasks:
        return {}


    from collections import defaultdict
    by_family: dict[str, list[dict]] = defaultdict(list)
    for t in failed_tasks:
        if not t.get("gamefile"):
            continue
        fam = str(t.get("task_type") or "").split("__")[-1]
        by_family[fam].append(t)








    os.makedirs(cache_dir, exist_ok=True)
    trajectories: dict[str, list[dict]] = {}
    uncached: dict[str, list[dict]] = defaultdict(list)
    _v10_partial = bool(getattr(cfg, "v10_teacher_signal", False)
                        and getattr(cfg, "v10_partial_traj_pairs", True))

    def _cache_hit(task: dict) -> bool:
        tid = str(task.get("id", ""))
        cache_path = os.path.join(cache_dir, f"{tid}.json")
        if not os.path.exists(cache_path):
            return False
        try:
            with open(cache_path, encoding="utf-8") as f:
                cached = json.load(f)
            won = bool(cached.get("won"))


            if cached.get("conversation") and (won or _v10_partial):
                trajectories[tid] = cached["conversation"]
                if meta_out is not None:
                    meta_out[tid] = {
                        "won": won,
                        "family": str(cached.get("family") or ""),
                        "progress": cached.get("progress"),
                    }
                return True
        except Exception:
            pass
        return False

    if getattr(cfg, "teacher_traj_merge", True):
        for fam, tasks in by_family.items():
            for task in sorted(tasks, key=lambda x: str(x.get("id", ""))):
                if not _cache_hit(task):
                    uncached[fam].append(task)

        selected: list[dict] = []
        for fam, tasks in uncached.items():
            selected.extend(tasks[:max_per_family])
        to_run = selected
    else:

        selected = []
        for fam, tasks in by_family.items():
            tasks_sorted = sorted(tasks, key=lambda x: str(x.get("id", "")))
            selected.extend(tasks_sorted[:max_per_family])
        to_run = []
        for task in selected:
            if not _cache_hit(task):
                to_run.append(task)

    if not trajectories and not to_run:
        return {}

    if to_run:
        print(f"    [teacher mining] {len(to_run)} tasks to run "
              f"(cached: {len(trajectories)})", flush=True)

        try:
            results = teacher_rollout(
                to_run, cfg=cfg, out_dir=os.path.join(cache_dir, "_tmp"),
            )
        except Exception as e:  # noqa: BLE001


            print(f"    [teacher mining] teacher rollout failed: {e} — "
                  f"using cached trajectories only", flush=True)
            results = []
        for r in results:
            tid = str(r.get("id", ""))
            won = bool(r.get("hard"))



            if not won and not _v10_partial:
                continue
            conv_path = os.path.join(cache_dir, "_tmp", "predictions",
                                     tid, "conversation.json")
            if not os.path.exists(conv_path):
                continue
            try:
                with open(conv_path, encoding="utf-8") as f:
                    conv = json.load(f) or []
                if conv:
                    trajectories[tid] = conv
                    fam = str(r.get("task_type") or "").split("__")[-1]
                    prog = (teacher_progress_signature(
                                conv, fam, str(r.get("task_description") or ""))
                            if _v10_partial else None)
                    if meta_out is not None:
                        meta_out[tid] = {"won": won, "family": fam,
                                         "progress": prog}

                    cache_path = os.path.join(cache_dir, f"{tid}.json")
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump({"won": won, "task_id": tid,
                                   "family": fam, "progress": prog,
                                   "conversation": conv}, f,
                                  ensure_ascii=False, indent=2)
            except Exception:
                continue

        import shutil
        tmp_dir = os.path.join(cache_dir, "_tmp")
        if os.path.exists(tmp_dir):
            try:
                shutil.rmtree(tmp_dir)
            except Exception:
                pass

    if meta_out is not None:
        n_won = sum(1 for t in trajectories
                    if (meta_out.get(t) or {}).get("won"))
        print(f"    [teacher mining] {len(trajectories)} trajectories "
              f"({n_won} won, {len(trajectories) - n_won} near-miss; "
              f"{len(to_run)} freshly rolled out)", flush=True)
    else:
        print(f"    [teacher mining] {len(trajectories)}/{len(trajectories) + len(to_run)} "
              f"successful teacher trajectories ({len(to_run)} freshly rolled out)",
              flush=True)
    return trajectories




def load_teacher_reference(item: dict) -> str:
    """Load teacher reference."""
    gamefile = str(item.get("gamefile") or "").strip()
    if not gamefile:
        return ""
    traj_path = os.path.join(os.path.dirname(gamefile), "traj_data.json")
    if not os.path.exists(traj_path):
        return ""
    try:
        with open(traj_path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return ""

    parts: list[str] = []
    anns = ((data.get("turk_annotations") or {}).get("anns") or [])
    task_descs = []
    seen = set()
    for ann in anns:
        td = str(ann.get("task_desc", "")).strip()
        if td and td not in seen:
            seen.add(td)
            task_descs.append(td)
            if len(task_descs) >= 2:
                break
    if task_descs:
        parts.append("## Human Task Description\n" + "\n".join(f"- {t}" for t in task_descs))

    high_descs = []
    seen_h = set()
    for ann in anns:
        for h in (ann.get("high_descs") or []):
            hs = str(h).strip()
            if hs and hs not in seen_h:
                seen_h.add(hs)
                high_descs.append(hs)
            if len(high_descs) >= 12:
                break
        if len(high_descs) >= 12:
            break
    if high_descs:
        parts.append("## Human High-Level Steps\n" +
                     "\n".join(f"{i+1}. {h}" for i, h in enumerate(high_descs)))

    high_pddl = (data.get("plan") or {}).get("high_pddl") or []
    steps: list[str] = []
    for idx, st in enumerate(high_pddl, 1):
        d = st.get("discrete_action") or {}
        action = str(d.get("action") or "").strip()
        args = [str(a).strip() for a in (d.get("args") or []) if str(a).strip()]
        if action and args:
            steps.append(f"{idx}. {action}({', '.join(args)})")
        elif action:
            steps.append(f"{idx}. {action}")
    if steps:
        parts.append("## Planner High-Level Actions\n" + "\n".join(steps))
    return "\n\n".join(parts)


def fmt_trajectory(conversation: list[dict]) -> str:
    """Fmt trajectory."""
    lines: list[str] = []
    for item in conversation:
        if not isinstance(item, dict):
            lines.append(f"[agent] {item}")
            continue
        if "content" in item and "action" not in item:
            tag = item.get("role") or f"turn {item.get('turn', '?')}"
            lines.append(f"[{tag}] {str(item.get('content') or '').strip()}")
            continue
        step = item.get("step", "?")
        reasoning = (item.get("reasoning") or "").strip()
        action = (item.get("action") or "").strip()
        feedback = (item.get("env_feedback") or "").strip()
        if reasoning:
            lines.append(f"[step {step} think] {reasoning}")
        lines.append(f"[step {step} action] {action}")
        lines.append(f"[step {step} obs]    {feedback}")
    return "\n".join(lines)
