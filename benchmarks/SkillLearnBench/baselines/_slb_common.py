"""SkillLearnBench integration utilities."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from core.skill_runner import (  # noqa: E402
    _load_task_config,
    _run_agent_streaming,
)

DEFAULT_TEACHER = "gpt-5.6-sol"






SPLIT_FILE = Path(os.environ.get(
    "SLB_SPLIT_FILE", Path(__file__).resolve().parents[1] / "split_full.json"))


def load_split() -> dict:
    """Return {task_id: {"train": [...], "val": [...], "test": [...]}} or {}."""
    try:
        return json.loads(SPLIT_FILE.read_text(encoding="utf-8")).get("tasks", {})
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as exc:
        print(f"[slb_common] WARN: split file {SPLIT_FILE} unreadable ({exc}) — "
              f"falling back to legacy instance discovery", file=sys.stderr)
        return {}


def docker(*args: str, timeout: int = 600, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True,
                          timeout=timeout, **kw)


def image_of(container: str) -> str:
    r = docker("inspect", container, "--format", "{{.Config.Image}}")
    return r.stdout.strip()


_BUILD_LOCK = "/tmp/slb_attempt_build.lock"


def _build_locked(method: str, build_fn, label: str):
    """Build locked."""
    import fcntl
    for attempt_no in (1, 2, 3):
        with open(_BUILD_LOCK, "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                r = build_fn(attempt_no)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
        if r.returncode == 0:
            return r
        print(f"[{method}] {label} build failed (attempt {attempt_no}): "
              f"{(r.stderr or r.stdout)[-1200:]}", file=sys.stderr)
    return r


def build_attempt_image(method: str, task_id: str, inst_idx: int,
                        inst_path: Path, agent: dict,
                        parent_image: str | None) -> str | None:
    """Build attempt image."""
    safe = re.sub(r"[^a-z0-9._-]", "-", f"{task_id}-{inst_idx}".lower())
    tag = f"slb_attv2-{safe}:stable"
    if subprocess.run(["docker", "image", "inspect", tag],
                      capture_output=True).returncode == 0:
        return tag

    if inst_idx >= 2:
        env_dir = inst_path / "environment"
        base_tag = f"{tag}-base"
        build_root = Path(tempfile.mkdtemp(prefix=f"{method}_sib_build_"))
        try:
            build_env = build_root / "environment"
            shutil.copytree(env_dir, build_env,
                            ignore=shutil.ignore_patterns("skills"))
            (build_env / "skills").mkdir(parents=True, exist_ok=True)
            r = _build_locked(
                method,
                lambda att: docker("build", "--network=host",
                                   *(["--no-cache"] if att >= 3 else []),
                                   "-t", base_tag, str(build_env),
                                   timeout=3600),
                f"sibling base {base_tag}")
            if r.returncode != 0:
                return None
        finally:
            shutil.rmtree(build_root, ignore_errors=True)
        parent = base_tag
    else:
        parent = parent_image

    bin_name = (agent.get("run") or "claude").split()[0]
    lines = [f"FROM {parent}"]
    if agent.get("runtime_deps"):
        lines.append(f"RUN {agent['runtime_deps']}")
    if agent.get("install"):
        lines.append(f"RUN {agent['install']}")

    lines.append(
        f"RUN command -v {bin_name} >/dev/null 2>&1 || "
        f"ln -sf \"$(npm prefix -g)/bin/{bin_name}\" /usr/local/bin/{bin_name}")
    lines.append(f"RUN command -v {bin_name} >/dev/null")
    r = _build_locked(
        method,
        lambda att: docker("build", "--network=host",
                           *(["--no-cache"] if att >= 3 else []),
                           "-t", tag, "-",
                           input="\n".join(lines) + "\n", timeout=3600),
        f"agent overlay {tag}")
    if r.returncode != 0:
        return None
    if inst_idx >= 2:
        docker("rmi", "-f", f"{tag}-base")
    return tag


def allowed_tools(agent: dict, task_path: Path) -> str:
    default_tools: list[str] = agent.get("default_tools", [])
    disallowed = set()
    cfg = _load_task_config(task_path)
    disallowed.update(cfg.get("agent", {}).get("disallowed_tools", []))
    return " ".join(t for t in default_tools if t not in disallowed)


def sync_library(container: str, library: dict[str, str], skill_dir: str) -> None:
    """Replace container skill_dir content with the current library."""
    docker("exec", container, "sh", "-c",
           f"rm -rf {skill_dir} && mkdir -p {skill_dir}")
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, content in library.items():
            d = Path(tmpdir) / name
            d.mkdir()
            (d / "SKILL.md").write_text(content, encoding="utf-8")
            docker("cp", str(d), f"{container}:{skill_dir}/")


def agent_selfcheck_cmd(agent: dict) -> str:
    """Agent selfcheck cmd."""
    if agent.get("selfcheck"):
        return agent["selfcheck"]
    binary = (agent.get("run") or "claude").split()[0]
    return f"command -v {binary} && {binary} --version"


def attempt(method: str, *, image: str, name: str, inst_path: Path,
            inst_instruction: str, logs_dir: Path, agent: dict,
            model_name: str, max_steps: int, library: dict[str, str],
            required_env: list[str], attempt_timeout: int,
            model_override: str | None = None) -> tuple[bool, str, str, int, str, bool]:
    """Implementation of attempt."""
    run_model = model_override or model_name
    logs_dir.mkdir(parents=True, exist_ok=True)
    env_args: list[str] = []
    for env_var in agent["env"]:
        val = os.environ.get(env_var)
        if val:
            env_args += ["-e", f"{env_var}={val}"]
    for env_var in required_env:
        val = os.environ.get(env_var)
        if val:
            env_args += ["-e", f"{env_var}={val}"]



    started = False
    for start_try in (1, 2):
        docker("rm", "-f", name)
        r = docker("run", "-d", "--network", "host", "--name", name,
                   "-v", f"{inst_path / 'tests'}:/tests:ro",
                   "-v", f"{logs_dir}:/logs",
                   *env_args, image, "sleep", "3600")
        if r.returncode != 0:
            return False, "", f"docker run failed: {(r.stderr or r.stdout)[:300]}", 0, "", True
        chk = docker("exec", name, "sh", "-c", agent_selfcheck_cmd(agent),
                     timeout=180)
        if chk.returncode == 0:
            started = True
            break
        print(f"[{method}] {name}: agent CLI selfcheck FAILED "
              f"(try {start_try}): {(chk.stderr or chk.stdout)[-200:].strip()}",
              file=sys.stderr)
    if not started:
        docker("rm", "-f", name)
        return False, "", "agent CLI selfcheck failed after rebuild", 0, "", True

    try:

        docker("exec", name, "mkdir", "-p", "/logs/agent", "/logs/verifier")
        skill_dir = agent.get("skill_dir", "/root/.claude/skills")
        sync_library(name, library, skill_dir)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                         delete=False) as f:
            f.write(inst_instruction)
            inst_file = f.name
        try:
            docker("cp", inst_file, f"{name}:/tmp/instruction.txt")
        finally:
            Path(inst_file).unlink(missing_ok=True)

        run_cmd = (
            agent["run"]
            .replace("{instruction_file}", "/tmp/instruction.txt")
            .replace("{model}", run_model)
            .replace("{max_steps}", str(max_steps))
            .replace("{allowed_tools}", allowed_tools(agent, inst_path))
            .replace("{extra_flags}", "")
        )
        traj_env = agent.get("trajectory_env", {})
        env_prefix = " ".join(f"{k}={v}" for k, v in traj_env.items() if v)
        if env_prefix:
            run_cmd = f"{env_prefix} {run_cmd}"
        tee_path = agent.get("trajectory_tee")
        if tee_path:
            run_cmd = f"({run_cmd}) 2>&1 | tee {tee_path}"
        run_cmd = f"timeout {attempt_timeout} sh -c '{run_cmd}'"

        _, stdout, stderr, steps = _run_agent_streaming(
            ["docker", "exec", name, "sh", "-c", run_cmd],
            max_steps=max_steps,
        )





        if steps == 0:
            print(f"[{method}] {name}: PHANTOM attempt (steps==0) — "
                  f"skipping verifier, excluding from learning", file=sys.stderr)
            return False, stdout, stderr, steps, "", True

        docker("exec", name, "rm", "-f", "/logs/verifier/reward.txt")
        (logs_dir / "verifier").mkdir(exist_ok=True)
        rw = logs_dir / "verifier" / "reward.txt"
        rw.unlink(missing_ok=True)
        v = docker("exec", name, "bash", "/tests/test.sh", timeout=1800)
        reward = 0
        if rw.exists():
            try:
                reward = int(rw.read_text(encoding="utf-8").strip())
            except ValueError:
                pass

        verifier_out = ((v.stdout or "") + (v.stderr or ""))[-2000:]
        return reward == 1, stdout, stderr, steps, verifier_out, False
    finally:
        docker("rm", "-f", name)


def traj_excerpt(stdout: str, limit: int = 3000) -> str:
    """Compact tail of stream-json stdout for teacher/optimizer prompts."""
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


def library_listing(library: dict[str, str]) -> str:
    if not library:
        return "(empty — no skills yet)"
    rows = []
    for name, content in sorted(library.items()):
        m = re.search(r"description:\s*(.+)", content)
        desc = m.group(1).strip() if m else "(no description)"
        rows.append(f"- {name}: {desc}")
    return "\n".join(rows)


def write_final_library(method: str, library: dict[str, str], container: str,
                        task_workdir: str, trial_path: Path) -> None:
    """Write final library."""
    host_lib = trial_path / f"{method}_library"
    if host_lib.exists():
        shutil.rmtree(host_lib)
    host_lib.mkdir(parents=True)
    dest = f"{task_workdir}/environment/skills"

    def _cx(*args: str) -> bool:
        for _ in range(2):
            r = docker(*args)
            if r.returncode == 0:
                return True
        print(f"[{method}] write_final_library FAILED: docker {' '.join(args)}: "
              f"{(r.stderr or r.stdout)[-300:]}", file=sys.stderr)
        return False

    _cx("exec", container, "sh", "-c", f"rm -rf {dest} && mkdir -p {dest}")
    for name, content in library.items():
        d = host_lib / name
        d.mkdir()
        body = content if content.startswith("---") else (
            f"---\nname: {name}\ndescription: {name} skill\n---\n\n" + content)
        (d / "SKILL.md").write_text(body, encoding="utf-8")
        _cx("exec", container, "mkdir", "-p", f"{dest}/{name}")
        _cx("cp", str(d / "SKILL.md"), f"{container}:{dest}/{name}/SKILL.md")


def llm_call(system: str, user: str, *, model: str | None = None,
             max_tokens: int = 4096) -> str:
    """Host-side teacher/optimizer call via OpenAI-compatible endpoint.

    gpt-5.6-sol locks default temperature — do NOT pass temperature explicitly.
    """
    model = model or os.environ.get("SLB_TEACHER_MODEL", DEFAULT_TEACHER)
    if not os.environ.get("OPENAI_API_KEY"):
        print("[slb_common] Error: OPENAI_API_KEY not set on host", file=sys.stderr)
        return ""
    try:
        from openai import OpenAI
    except ImportError:
        print("[slb_common] Error: 'openai' package not installed", file=sys.stderr)
        return ""
    client = OpenAI()
    for _try in range(3):
        r = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        out = (r.choices[0].message.content or "").strip()
        if out:
            return out



        print(f"[slb_common] llm_call empty response "
              f"(finish={r.choices[0].finish_reason}, try {_try+1}/3) — retrying",
              file=sys.stderr)
    return ""


def discover_instances(task_path: Path, max_instances: int = 4,
                       roles: tuple[str, ...] = ("train",),
                       ) -> list[tuple[int, Path]]:
    """Instances for the given split roles (default: train).

    With split_full.json present, returns exactly the instances listed under
    the requested role(s) for this task (sorted, de-duplicated); held-out
    instances of other roles are never touched. Without a split file/entry,
    falls back to legacy siblings 1..max_instances.
    """
    task_id = task_path.parent.name
    cfg = load_split().get(task_id)
    if cfg is not None:
        idxs = sorted({i for r in roles for i in cfg.get(r, [])})
        instances: list[tuple[int, Path]] = []
        for i in idxs:
            p = task_path.parent / f"{task_id}-{i}"
            if (p / "instruction.md").exists() and (p / "tests" / "test.sh").exists():
                instances.append((i, p))
            else:
                print(f"[slb_common] WARN: split instance {task_id}-{i} missing "
                      f"instruction/tests — skipped", file=sys.stderr)
        return instances


    if "train" not in roles:
        return []
    instances = []
    for i in range(1, max_instances + 1):
        p = task_path.parent / f"{task_id}-{i}"
        if (p / "instruction.md").exists() and (p / "tests" / "test.sh").exists():
            instances.append((i, p))
    return instances
