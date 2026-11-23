"""SkillLearnBench integration utilities."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))
sys.path.insert(0, str(Path(__file__).parents[1]))
import _slb_common as C  # noqa: E402
from core.skill_runner import (  # noqa: E402
    _extract_skills,
    _load_task_config,
)

METHOD = "evomoskill"

_TEACHER_SYSTEM = """\
You are a Teacher diagnosing why a student agent failed a task in a sandboxed \
environment. The student had access to a library of reusable skill documents \
(SKILL.md files, auto-discovered by the agent CLI).

Your job: propose ONE new skill or a PATCH to one existing skill that would \
prevent this class of failure. Rules:
- Be concrete and mechanism-level: exact commands, exact file formats, exact \
pitfalls to avoid — not generic advice like "be careful" or "double-check".
- Ground the skill in the observed failure: quote the failing step, then give \
the procedure that would have succeeded.
- Keep the skill general enough to help on sibling instances of this task \
family, not just this exact instance.
- Do NOT restate the task instruction; do NOT include instance-specific \
answers (file names/values unique to this instance).

Output one or more [SKILL]...[/SKILL] blocks with YAML frontmatter:
[SKILL]
---
name: <skill-name>  (lowercase, hyphenated; reuse an existing name to PATCH it)
description: <when to use this skill and what it does — be specific>
---

... skill body in markdown ...
[/SKILL]

Output ONLY [SKILL] blocks — no explanations."""

_TEACHER_USER = """\
## Task instruction:
```
{instruction}
```

## Current skill library (names + descriptions):
{library_listing}

## Student trajectory (tail, stream-json events):
```
{trajectory}
```

## Verifier output:
```
{verifier_out}
```

Diagnose the failure and propose skill(s)."""


def _teacher_call(prompt: str) -> str:
    """Host-side teacher call through a user-configured OpenAI-compatible endpoint.

    gpt-5.6-sol locks default temperature — do NOT pass temperature explicitly.
    """
    model = os.environ.get("EVOMOSKILL_TEACHER_MODEL", "gpt-5.6-sol")
    if not os.environ.get("OPENAI_API_KEY"):
        print("[evomoskill] Error: OPENAI_API_KEY not set on host", file=sys.stderr)
        return ""
    try:
        from openai import OpenAI
    except ImportError:
        print("[evomoskill] Error: 'openai' package not installed", file=sys.stderr)
        return ""
    client = OpenAI()
    r = client.chat.completions.create(
        model=model,
        max_tokens=4096,
        messages=[
            {"role": "system", "content": _TEACHER_SYSTEM},
            {"role": "user", "content": prompt},
        ],
    )
    return (r.choices[0].message.content or "").strip()


def _docker(*args: str, timeout: int = 600, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True,
                          timeout=timeout, **kw)


def _image_of(container: str) -> str:
    r = _docker("inspect", container, "--format", "{{.Config.Image}}")
    return r.stdout.strip()


def _build_attempt_image(task_id: str, inst_idx: int, inst_path: Path,
                         agent: dict, parent_image: str | None) -> str | None:
    """Build attempt image."""
    return C.build_attempt_image(METHOD, task_id, inst_idx, inst_path, agent,
                                 parent_image)


def _allowed_tools(agent: dict, task_path: Path) -> str:
    default_tools: list[str] = agent.get("default_tools", [])
    disallowed = set()
    cfg = _load_task_config(task_path)
    disallowed.update(cfg.get("agent", {}).get("disallowed_tools", []))
    return " ".join(t for t in default_tools if t not in disallowed)


def _sync_library(container: str, library: dict[str, str], skill_dir: str) -> None:
    """Replace container skill_dir content with the current library."""
    _docker("exec", container, "sh", "-c",
            f"rm -rf {skill_dir} && mkdir -p {skill_dir}")
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, content in library.items():
            d = Path(tmpdir) / name
            d.mkdir()
            (d / "SKILL.md").write_text(content, encoding="utf-8")
            _docker("cp", str(d), f"{container}:{skill_dir}/")


def _attempt(*, image: str, name: str, inst_path: Path, inst_instruction: str,
             logs_dir: Path, agent: dict, model_name: str, max_steps: int,
             library: dict[str, str], required_env: list[str],
             attempt_timeout: int) -> tuple[bool, str, str, int, str, bool]:
    """Attempt."""
    return C.attempt(METHOD, image=image, name=name, inst_path=inst_path,
                     inst_instruction=inst_instruction, logs_dir=logs_dir,
                     agent=agent, model_name=model_name, max_steps=max_steps,
                     library=library, required_env=required_env,
                     attempt_timeout=attempt_timeout)


def _traj_excerpt(stdout: str, limit: int = 3000) -> str:
    """Compact tail of stream-json stdout for the teacher prompt."""
    lines = [l for l in stdout.splitlines() if l.strip()]
    tail = lines[-40:]
    out = []
    for l in tail:
        try:
            ev = json.loads(l)
            t = ev.get("type")
            if t == "assistant":
                for c in ev.get("message", {}).get("content", []):
                    if c.get("type") == "text":
                        out.append(f"[text] {c.get('text', '')[:200]}")
                    elif c.get("type") == "tool_use":
                        inp = json.dumps(c.get("input", {}))[:200]
                        out.append(f"[tool_use] {c.get('name')}: {inp}")
            elif t == "user":
                content = ev.get("message", {}).get("content", [])
                if isinstance(content, list):
                    for c in content:
                        if c.get("type") == "tool_result":
                            body = str(c.get("content", ""))[:200]
                            out.append(f"[tool_result] {body}")
            elif t == "result":
                out.append(f"[result] {str(ev.get('result', ''))[:300]}")
        except (json.JSONDecodeError, TypeError, KeyError):
            out.append(l[:200])
    return "\n".join(out)[-limit:]


def _library_listing(library: dict[str, str]) -> str:
    if not library:
        return "(empty — no skills yet)"
    rows = []
    for name, content in sorted(library.items()):
        m = re.search(r"description:\s*(.+)", content)
        desc = m.group(1).strip() if m else "(no description)"
        rows.append(f"- {name}: {desc}")
    return "\n".join(rows)


def _write_final_library(library: dict[str, str], container: str,
                         task_workdir: str, trial_path: Path) -> None:
    """Persist final library host-side + into main container for artifact copy-out."""
    host_lib = trial_path / "evomoskill_library"
    if host_lib.exists():
        shutil.rmtree(host_lib)
    host_lib.mkdir(parents=True)
    dest = f"{task_workdir}/environment/skills"
    _docker("exec", container, "sh", "-c", f"rm -rf {dest} && mkdir -p {dest}")
    for name, content in library.items():
        d = host_lib / name
        d.mkdir()
        body = content if content.startswith("---") else (
            f"---\nname: {name}\ndescription: {name} skill\n---\n\n" + content)
        (d / "SKILL.md").write_text(body, encoding="utf-8")
        _docker("exec", container, "mkdir", "-p", f"{dest}/{name}")
        _docker("cp", str(d / "SKILL.md"), f"{container}:{dest}/{name}/SKILL.md")


def run(
    *,
    container_name: str,
    task_path: Path,
    trial_path: Path,
    agent: dict,
    model_name: str,
    instruction: str,
    task_workdir: str,
    max_rounds: int,
    max_steps: int,
) -> tuple[bool, int, str, str, int | None]:
    """EvoMoSkill training loop over sibling train instances (see module docstring)."""
    epochs = int(os.environ.get("EVOMOSKILL_EPOCHS", max(max_rounds, 1)))
    max_instances = int(os.environ.get("EVOMOSKILL_MAX_INSTANCES", "4"))
    gate_on = os.environ.get("EVOMOSKILL_GATE", "1") == "1"



    coldstart_free = os.environ.get("EVOMOSKILL_COLDSTART_FREE", "1") == "1"
    attempt_timeout = int(os.environ.get("EVOMOSKILL_ATTEMPT_TIMEOUT", "1800"))

    task_id = task_path.parent.name

    instances: list[tuple[int, Path]] = []
    for i in range(1, max_instances + 1):
        p = task_path.parent / f"{task_id}-{i}"
        if (p / "instruction.md").exists() and (p / "tests" / "test.sh").exists():
            instances.append((i, p))




    split_path = Path(__file__).parents[2] / "split_full.json"
    if split_path.exists():
        try:
            spec = json.loads(split_path.read_text(encoding="utf-8"))[
                "tasks"].get(task_id, {})
            train_ids = set(spec.get("train", []))
            if train_ids:
                instances = [(i, p) for i, p in instances if i in train_ids]
        except Exception as exc:
            print(f"[evomoskill] split_full.json unreadable ({exc}) — "
                  f"falling back to 1..N", file=sys.stderr)
    if not instances:
        print("[evomoskill] no train instances found", file=sys.stderr)
        return False, 0, "", "no train instances", 0

    parent_image = _image_of(container_name)
    print(f"[evomoskill] task={task_id} instances={[i for i, _ in instances]} "
          f"epochs={epochs} gate={'on' if gate_on else 'off'} "
          f"parent_image={parent_image}")

    library: dict[str, str] = {}
    passed_ever: dict[int, bool] = {}
    total_steps = 0
    last_stdout = last_stderr = ""
    inst1_final_passed = False
    log: list[dict] = []
    t0 = time.time()

    attempts_dir = trial_path / "evomoskill_attempts"

    for epoch in range(1, epochs + 1):
        for inst_idx, inst_path in instances:
            inst_instruction = (inst_path / "instruction.md").read_text(
                encoding="utf-8").strip()
            image = _build_attempt_image(task_id, inst_idx, inst_path, agent,
                                         parent_image)
            if image is None:
                print(f"[evomoskill] e{epoch}i{inst_idx}: image build failed — skip")
                log.append({"epoch": epoch, "instance": inst_idx,
                            "error": "image_build_failed"})
                continue
            cfg = _load_task_config(inst_path)
            req_env = cfg.get("environment", {}).get("required_env", [])
            name = f"{container_name}-e{epoch}i{inst_idx}".replace("_", "-")
            logs_dir = attempts_dir / f"e{epoch}_i{inst_idx}"

            print(f"[evomoskill] e{epoch}i{inst_idx}: attempt "
                  f"(library={len(library)} skills)...")
            passed, out, err, steps, vout, phantom = _attempt(
                image=image, name=name, inst_path=inst_path,
                inst_instruction=inst_instruction, logs_dir=logs_dir,
                agent=agent, model_name=model_name, max_steps=max_steps,
                library=library, required_env=req_env,
                attempt_timeout=attempt_timeout)
            if phantom:


                rec = {"epoch": epoch, "instance": inst_idx, "phantom": True,
                       "library_size": len(library)}
                log.append(rec)
                print(f"[evomoskill] e{epoch}i{inst_idx}: PHANTOM — skip "
                      f"(excluded from learning)")
                continue
            total_steps += steps
            last_stdout, last_stderr = out, err
            passed_ever[inst_idx] = passed_ever.get(inst_idx, False) or passed
            if inst_idx == 1:
                inst1_final_passed = passed
            rec = {"epoch": epoch, "instance": inst_idx, "passed": passed,
                   "steps": steps, "library_size": len(library)}
            log.append(rec)
            print(f"[evomoskill] e{epoch}i{inst_idx}: {'PASS' if passed else 'FAIL'}")

            if passed:
                continue


            prompt = _TEACHER_USER.format(
                instruction=inst_instruction[:3000],
                library_listing=_library_listing(library),
                trajectory=_traj_excerpt(out),
                verifier_out=vout or "(no verifier output)")
            raw = _teacher_call(prompt)
            teach_dir = attempts_dir / "teacher"
            teach_dir.mkdir(exist_ok=True)
            (teach_dir / f"e{epoch}i{inst_idx}_prompt.txt").write_text(
                prompt, encoding="utf-8")
            (teach_dir / f"e{epoch}i{inst_idx}_response.txt").write_text(
                raw, encoding="utf-8")
            candidates = _extract_skills(raw)
            if not candidates:
                print(f"[evomoskill] e{epoch}i{inst_idx}: teacher produced no "
                      f"[SKILL] blocks — skip")
                rec["teacher"] = "no_skills"
                continue
            cand_lib = dict(library)
            for sname, scontent in candidates:
                sname = re.sub(r"[^a-zA-Z0-9_-]", "-", sname).strip("-")
                if sname:
                    cand_lib[sname] = scontent
            rec["candidates"] = [n for n, _ in candidates]

            if not gate_on:
                library = cand_lib
                rec["gate"] = "accepted_ungated"
                continue

            if coldstart_free and not library:


                library = cand_lib
                rec["gate"] = "accepted_coldstart"
                print(f"[evomoskill] e{epoch}i{inst_idx}: cold-start ACCEPT "
                      f"(library now {len(library)} skills)")
                continue


            print(f"[evomoskill] e{epoch}i{inst_idx}: gate re-attempt "
                  f"({len(candidates)} candidate skill(s))...")
            gname = f"{container_name}-e{epoch}i{inst_idx}g".replace("_", "-")
            glogs = attempts_dir / f"e{epoch}_i{inst_idx}_gate"
            gpass, gout, gerr, gsteps, _, gphantom = _attempt(
                image=image, name=gname, inst_path=inst_path,
                inst_instruction=inst_instruction, logs_dir=glogs,
                agent=agent, model_name=model_name, max_steps=max_steps,
                library=cand_lib, required_env=req_env,
                attempt_timeout=attempt_timeout)
            if gphantom:


                rec["gate"] = "phantom_skip"
                print(f"[evomoskill] e{epoch}i{inst_idx}: gate PHANTOM — "
                      f"no verdict")
                continue
            total_steps += gsteps
            if not gpass:
                rec["gate"] = "rejected_still_fails"
                print(f"[evomoskill] e{epoch}i{inst_idx}: gate REJECT "
                      f"(still fails)")
                continue


            reg_ok = True
            reg_targets = [j for j, ok in passed_ever.items()
                           if ok and j != inst_idx]
            if reg_targets:
                rj = reg_targets[0]
                rpath = task_path.parent / f"{task_id}-{rj}"
                rimage = _build_attempt_image(task_id, rj, rpath, agent,
                                              parent_image)
                if rimage is not None:
                    rinst = (rpath / "instruction.md").read_text(
                        encoding="utf-8").strip()
                    rcfg = _load_task_config(rpath)
                    rreq = rcfg.get("environment", {}).get("required_env", [])
                    rname = f"{container_name}-e{epoch}i{inst_idx}r".replace("_", "-")
                    rlogs = attempts_dir / f"e{epoch}_i{inst_idx}_regress"
                    rpass, _, _, rsteps, _, rphantom = _attempt(
                        image=rimage, name=rname, inst_path=rpath,
                        inst_instruction=rinst, logs_dir=rlogs,
                        agent=agent, model_name=model_name,
                        max_steps=max_steps, library=cand_lib,
                        required_env=rreq, attempt_timeout=attempt_timeout)
                    if rphantom:


                        rec["regression_phantom"] = True
                    else:
                        total_steps += rsteps
                        reg_ok = rpass
                        rec["regression_instance"] = rj
                        rec["regression_passed"] = rpass

            if reg_ok:
                library = cand_lib
                rec["gate"] = "accepted"
                print(f"[evomoskill] e{epoch}i{inst_idx}: gate ACCEPT "
                      f"(library now {len(library)} skills)")
            else:
                rec["gate"] = "rejected_regression"
                print(f"[evomoskill] e{epoch}i{inst_idx}: gate REJECT "
                      f"(regression on i{reg_targets[0]})")


            (trial_path / "evomoskill_log.json").write_text(
                json.dumps(log, indent=2), encoding="utf-8")

    _write_final_library(library, container_name, task_workdir, trial_path)
    (trial_path / "evomoskill_log.json").write_text(
        json.dumps(log, indent=2), encoding="utf-8")
    elapsed = (time.time() - t0) / 60
    print(f"[evomoskill] done: {len(library)} skills, "
          f"{sum(1 for r in log if r.get('passed'))}/{len([r for r in log if 'passed' in r])} "
          f"attempts passed, {total_steps} steps, {elapsed:.1f} min")
    return inst1_final_passed, total_steps, last_stdout, last_stderr, epochs
