"""Small-patch evolution utilities for SpreadsheetBench.

This module is reached only from the SpreadsheetBench patch-evolution path.
It supports an optional user-supplied seed manual, bounded patch proposals,
held-out paired gates, checkpoint selection, execution hygiene, and machine-
readable failure categories. No seed manual or template bank is bundled.
"""
from __future__ import annotations

import json
import os
import re


def load_seed_manual(cfg, spec_override: str = "") -> str:
    """Load an optional user-supplied seed manual from a filesystem path.

    An empty specification selects a cold start. ``spec_override`` supports
    comparing two explicit seed files without modifying the primary config.
    """
    spec = (spec_override
            or str(getattr(cfg, "sb_seed_manual", "") or "")).strip()
    if not spec:
        return ""
    path = os.path.abspath(os.path.expanduser(spec))
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError as e:
        print(f"  [sb_v4] WARN: seed manual unreadable ({path}: {e}) — "
              f"falling back to empty cold start", flush=True)
        return ""















_INFRA_PREFIXES = ("exception:", "worker exception")


def failure_signature(result: dict) -> str:
    fr = str(result.get("fail_reason") or "")
    if not result.get("agent_ok", True):
        if fr == "no-test-cases":
            return "infra:no-test-cases"
        return f"infra:{fr.split(':', 1)[0] or 'unknown'}"
    if fr.startswith(_INFRA_PREFIXES):
        return "infra:api"
    if fr == "no-test-cases":
        return "infra:no-test-cases"
    if fr == "empty-code-block":
        return "empty-code"
    if fr.startswith("output-not-found"):
        return "no-output"
    if fr.startswith("exec-error"):
        return "exec-error"
    if fr.startswith("eval-mismatch"):
        if "pred=None" in fr:
            return "none-value"
        return "wrong-values"
    if result.get("hard"):
        return "ok"
    return "wrong-values" if fr == "" and not result.get("hard") else "other"





_CELL_REF_RE = re.compile(r"value@[^!]*!?\$?([A-Z]{1,3})\$?([0-9]{1,5})")


def none_value_subtype(result: dict, pred_dir: str = "") -> str:
    """None value subtype."""
    fr = str(result.get("fail_reason") or "")
    m = _CELL_REF_RE.search(fr)
    if not m or not pred_dir:
        return "none-value"
    col, row = m.group(1), m.group(2)
    tid = str(result.get("id") or result.get("gamefile") or "")
    cp = os.path.join(pred_dir, tid, "code.py")
    try:
        with open(cp, encoding="utf-8", errors="replace") as f:
            code = f.read()
    except OSError:
        return "none-value"


    col_idx = 0
    for ch in col:
        col_idx = col_idx * 26 + (ord(ch) - 64)
    tried = (re.search(rf"[\"']{col}{row}[\"']", code) is not None
             or re.search(rf"coordinate\s*=\s*[\"']{col}{row}[\"']",
                          code) is not None
             or (re.search(rf"row\s*=\s*{row}\b", code) is not None
                 and re.search(rf"column\s*=\s*{col_idx}\b", code)
                 is not None))
    if not tried:
        return "none-value:missing-write"

    formula = re.search(
        rf"[\"']{col}{row}[\"'][^\n]*=[^\n]*[\"']=", code) or re.search(
        rf"coordinate\s*=\s*[\"']{col}{row}[\"'][^\n]*value\s*=\s*[\"']=",
        code) or re.search(
        rf"row\s*=\s*{row}\b[^\n]*column\s*=\s*{col_idx}\b[^\n]*"
        rf"value\s*=\s*f?[\"']=", code)
    return "none-value:formula-disease" if formula else "none-value"


def is_infra_failure(result: dict) -> bool:
    """sb_gate_hygiene: trials with these signatures are excluded from
    paired diffs (both legs dropped), never counted as 0."""
    return failure_signature(result).startswith("infra:")


def is_phantom(result: dict) -> bool:
    """Is phantom."""
    return failure_signature(result) == "no-output"


def classify_failures(results: list[dict], pred_dir: str = "",
                      subtyping: bool = False) -> list[dict]:
    """Implementation of classify failures."""
    out = []
    for r in results:
        if r.get("hard"):
            continue
        sig = failure_signature(r)
        if subtyping and sig == "none-value" and pred_dir:
            sig = none_value_subtype(r, pred_dir)
        rec = {
            "id": str(r.get("id") or r.get("gamefile") or ""),
            "task_type": str(r.get("task_type") or ""),
            "instruction": str(r.get("task_description") or "")[:600],
            "signature": sig,
            "fail_reason": str(r.get("fail_reason") or "")[:300],
            "n_pass": r.get("n_pass", 0), "n_cases": r.get("n_cases", 0),
        }
        if pred_dir:
            td = os.path.join(pred_dir, rec["id"])
            try:
                cp = os.path.join(td, "code.py")
                if os.path.exists(cp):
                    with open(cp, encoding="utf-8", errors="replace") as f:
                        rec["code_tail"] = f.read()[-1500:]
                cj = os.path.join(td, "conversation.json")
                if os.path.exists(cj):
                    with open(cj, encoding="utf-8", errors="replace") as f:
                        conv = json.load(f)

                    for m in reversed(conv):
                        if m.get("role") == "user":
                            rec["feedback_tail"] = str(
                                m.get("content") or "")[-800:]
                            break
            except Exception:  # noqa: BLE001 — material enrichment must
                pass
        out.append(rec)
    return out




_CELL_WRITE_RE = re.compile(
    r"""(?x)                      # hardcoded cell-value writes, e.g.
    (?:ws|sheet|ws1|wb\[[^\]]+\]) #   ws["B5"] = 420  |  ws['A1']='X'
    \[\s*["'][A-Z]{1,3}[0-9]{1,4}["']\s*\]\s*=\s*[-+0-9"']""")
_TASK_ID_RE = re.compile(r"\b\d{4,6}\b")


def sb_rule_lint(rule_text: str, train_ids: set[str],
                 max_chars: int = 1200) -> str:
    """Implementation of sb rule lint."""
    t = (rule_text or "").strip()
    if not t:
        return "empty rule"
    if len(t) > max_chars:
        return f"too long ({len(t)} > {max_chars} chars)"
    for m in _TASK_ID_RE.findall(t):
        if m in train_ids:
            return f"mentions train task id {m} (hardcoding risk)"
    if _CELL_WRITE_RE.search(t):
        return "hardcoded cell-value write (ws[\"B5\"] = <literal>)"
    if "spreadsheet/" in t:
        return "mentions a dataset path (task-specific)"
    return ""




_PATCH_SYSTEM = """\
You are the skill librarian for a spreadsheet-automation agent. The agent \
writes ONE Python (openpyxl/pandas) script per task; the harness compares \
answer-region cells against a golden workbook BY VALUE (openpyxl with \
data_only=True — formulas are NOT evaluated).

You maintain a Markdown operating manual that is injected into the agent's \
system prompt for EVERY task. You improve it ONE SMALL RULE AT A TIME.

Output contract — reply with ONLY a JSON array of 1..{max_patches} patches:
[
  {{
    "section": "<existing manual section title to file under, or a new short title>",
    "rule": "<one imperative rule, concrete and mechanistic>",
    "trigger": "<when this rule fires — the recognizable situation>",
    "counterexample": "<a concrete case where NOT applying the rule (or misapplying it) loses>",
    "support": ["<ids of the failed tasks below that motivated this rule>"]
  }}
]

Hard requirements:
- Each rule must be VALUE-SEMANTIC level (how to get the right VALUE into \
the right cell), not task-specific. It must plausibly help on UNSEEN tasks.
- NEVER hardcode: no task ids in the rule text, no literal cell values or \
ranges copied from one task, no dataset paths. Support ids go ONLY in the \
support field.
- Prefer rules that fix the DOMINANT failure signature below. If many \
failures are `none-value` (target cell read back empty — formula not \
evaluated or never written), the fix is almost always: compute in Python, \
write the concrete value, reopen with data_only=True and verify.
- Do not restate rules already in the manual — extend or sharpen them.
- Each rule ≤ {max_chars} characters of Markdown in "rule"."""



_PATCH_SYSTEM_EXAMPLES = """\
- EXEMPLAR SKELETONS: when the failure signature is `none-value:missing-write`, \
`none-value`, structural-edit or output-layout (the agent did not write the \
cells it should have), you MUST attach an `example` field: an ANONYMIZED \
Python/openpyxl skeleton (≤ {example_max_chars} chars) showing what conforming \
code looks like for that situation. Use placeholder names (SHEET, COL_HEADER, \
total_row, ...) — NEVER a real task id, file path, sheet name from the \
failures, or golden value. Pure value-semantics rules may omit it."""

_PATCH_SYSTEM_CLUSTERS = """\
- CLUSTERS: if several failures share one root cause, you may emit 2-3 patches \
with the SAME non-empty "cluster" key (a short slug). Patches in one cluster \
are measured TOGETHER as a single candidate — design them to cooperate."""


_PATCH_SYSTEM_TEMPLATES = """\
- TEMPLATE CHANNEL: the user message ends with a bank of USER-SUPPLIED whole-script \
skeletons, grouped by output shape. When a failure cluster matches a template's \
"when" situation, attach "template": "<id>" to the patch — the bank skeleton is \
rendered as that patch's exemplar. NEVER invent template ids — use only ids listed."""





def load_template_bank(spec: str) -> list[dict]:
    """Load an optional user-supplied template bank from a JSON file.

    An empty specification disables the channel. Malformed or missing input
    also disables it so training can continue without template suggestions.
    """
    spec = (spec or "").strip()
    if not spec:
        return []
    path = os.path.abspath(os.path.expanduser(spec))
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:  # noqa: BLE001
        return []
    out = []
    raw = data.get("templates") if isinstance(data, dict) else []
    for t in raw or []:
        if not isinstance(t, dict):
            continue
        tid = str(t.get("id") or "").strip()
        skel = str(t.get("skeleton") or "").strip()
        if not tid or not skel:
            continue
        out.append({"id": tid,
                    "family": str(t.get("family") or "").strip(),
                    "name": str(t.get("name") or "").strip(),
                    "when": str(t.get("when") or "").strip(),
                    "skeleton": skel})
    return out


def template_bank_prompt_block(bank: list[dict]) -> str:
    """The '## Available template skeletons' appendix for the teacher
    prompt (ids are the only legal values of a patch's "template" field)."""
    lines = ["## Available template skeletons "
             "(user-supplied references — use ids only)"]
    for t in bank:
        lines.append(f"### {t['id']} [{t['family']}] {t['name']}")
        if t["when"]:
            lines.append(f"when: {t['when']}")
        lines.append("```python")
        lines.append(t["skeleton"])
        lines.append("```")
        lines.append("")
    return "\n".join(lines).rstrip()


def resolve_template(template_id: str, bank: list[dict]) -> tuple[str, str]:
    """(skeleton, reject-reason). "" skeleton + non-empty reason = reject."""
    tid = (template_id or "").strip()
    if not tid:
        return "", "empty template id"
    if not bank:
        return "", ("template channel on but the bank is empty "
                    "(sb_template_bank)")
    for t in bank:
        if t["id"] == tid:
            return t["skeleton"], ""
    known = ", ".join(t["id"] for t in bank)
    return "", f"unknown template id {tid!r} (bank: {known})"


def build_patch_prompt(manual: str, failures: list[dict],
                       max_patches: int, max_chars: int,
                       *, rejection_memory: list[dict] | None = None,
                       bucket: bool = False,
                       examples: bool = False,
                       example_max_chars: int = 500,
                       clusters: bool = False,
                       bucket_rotate: int = 0,
                       template_bank: list[dict] | None = None
                       ) -> tuple[str, str]:
    """Implementation of build patch prompt."""
    sys_p = _PATCH_SYSTEM.format(max_patches=max(1, max_patches),
                                 max_chars=max_chars)
    if examples:
        sys_p += "\n" + _PATCH_SYSTEM_EXAMPLES.format(
            example_max_chars=example_max_chars)
    if clusters:
        sys_p += "\n" + _PATCH_SYSTEM_CLUSTERS
    if template_bank:
        sys_p += "\n" + _PATCH_SYSTEM_TEMPLATES
    lines = ["## Current manual", "```markdown", manual.strip() or "(empty)",
             "```"]
    if rejection_memory:
        lines += ["", "## DO NOT RE-PROPOSE (already rejected or covered)"]
        for r in rejection_memory:
            lines.append(f"- {r.get('rule', '')} — {r.get('reason', '')}")
    lines += ["", "## Student failures this round (train split)"]
    if bucket:
        by_sig: dict[str, list[dict]] = {}
        for f in failures:
            by_sig.setdefault(f["signature"], []).append(f)
        sigs = sorted(by_sig, key=lambda s: -len(by_sig[s]))
        if bucket_rotate and sigs:
            k = bucket_rotate % len(sigs)
            sigs = sigs[k:] + sigs[:k]
        for sig in sigs:
            group = by_sig[sig]
            lines.append(f"## signature={sig} — {len(group)} task(s)")
            for f in group[:3]:
                lines.append(_failure_block(f))
            for f in group[3:]:
                lines.append(f"- (also) task {f['id']} [{f['task_type']}] "
                             f"{f.get('fail_reason', '')[:120]}")
            lines.append("")
    else:
        for f in failures:
            lines.append(_failure_block(f))
            lines.append("")
    if template_bank:
        lines += ["", template_bank_prompt_block(template_bank)]
    return sys_p, "\n".join(lines)


def _failure_block(f: dict) -> str:
    parts = [f"### task {f['id']} [{f['task_type']}] "
             f"signature={f['signature']} "
             f"passed {f['n_pass']}/{f['n_cases']}",
             f"instruction: {f['instruction']}"]
    if f.get("fail_reason"):
        parts.append(f"first mismatch: {f['fail_reason']}")
    if f.get("feedback_tail"):
        parts.append(f"verifier feedback (tail): {f['feedback_tail']}")
    if f.get("code_tail"):
        parts.append(f"student code (tail):\n```python\n"
                     f"{f['code_tail']}\n```")
    return "\n".join(parts)


def parse_patches(text: str) -> list[dict]:
    """Extract the JSON array from a teacher reply (fences tolerated)."""
    t = (text or "").strip()
    m = re.search(r"\[.*\]", t, re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return []
    out = []
    for p in arr if isinstance(arr, list) else []:
        if not isinstance(p, dict):
            continue
        rule = str(p.get("rule") or "").strip()
        if not rule:
            continue
        out.append({
            "section": str(p.get("section") or "Additional rules").strip(),
            "rule": rule,
            "trigger": str(p.get("trigger") or "").strip(),
            "counterexample": str(p.get("counterexample") or "").strip(),
            "support": [str(s) for s in (p.get("support") or [])][:8],




            "example": str(p.get("example") or "").strip(),
            "cluster": str(p.get("cluster") or "").strip(),


            "template": str(p.get("template") or "").strip(),
        })
    return out





def render_patch_block(patch: dict) -> str:
    bits = [f"- **{patch['rule']}**"]
    if patch.get("trigger"):
        bits.append(f"  (when: {patch['trigger']})")
    if patch.get("counterexample"):
        bits.append(f"  counterexample: {patch['counterexample']}")
    if patch.get("support"):
        bits.append(f"  [support: {', '.join(patch['support'])}]")



    if patch.get("example"):
        ex = str(patch["example"]).strip()
        bits.append("  示例骨架 (anonymized — adapt names to the task):")
        bits.append("  ```python")
        bits.extend(f"  {ln}" for ln in ex.split("\n"))
        bits.append("  ```")
    return "\n".join(bits)


def apply_patch_to_manual(manual: str, patch: dict) -> str:
    """Append the patch under its `## <section>` header (case-insensitive);
    missing section → append a new section at the end. Never reorders or
    rewrites existing lines."""
    body = (manual or "").rstrip()
    block = render_patch_block(patch)
    sec = re.escape(str(patch.get("section") or "").strip())
    if sec:
        m = re.search(rf"(?mi)^##\s+.*{sec}.*$", body)
        if m:

            nxt = re.search(r"(?m)^##\s", body[m.end():])
            ins = m.end() + (nxt.start() if nxt else len(body) - m.end())
            return (body[:ins].rstrip() + "\n\n" + block + "\n"
                    + body[ins:].lstrip("\n")).rstrip() + "\n"
    title = str(patch.get("section") or "Additional rules").strip()
    return (body + f"\n\n## {title}\n\n{block}\n").lstrip()




_WS_RE = re.compile(r"\s+")


def norm_text(s: str) -> str:
    """Whitespace-collapsed lowercase text — duplicate detection."""
    return _WS_RE.sub(" ", (s or "").strip().lower())


def run_gate_leg(items, manual, cfg, out_dir, tag, temperature=0.1):
    """One measurement leg: every item with the same manual injected,
    eval-parity (fixed temperature, no gold feedback)."""
    from .rollout import run_spreadsheetbench_batch_with_chatfn
    inject = bool((manual or "").strip())
    return run_spreadsheetbench_batch_with_chatfn(
        items, skill_fn=None, skill_content=(manual or ""),
        role="student", data_root=str(getattr(cfg, "sb_data_root", "") or ""),
        out_root=out_dir,
        max_api_workers=min(int(getattr(cfg, "max_api_workers", 16) or 16),
                            max(1, len(items))),
        max_completion_tokens=int(getattr(cfg, "target_max_tokens", 32768)),
        result_ids=[str(it.get("id")) for it in items],
        inject_skill=inject, temperature=temperature,
        max_turns=int(getattr(cfg, "sb_max_turns", 30)),
        use_eval_feedback=False)


def paired_gate(items, base_manual, cand_manual, cfg, out_dir, tag,
                *, hygiene=True, temperature=0.1, base_by_id=None,
                log=print) -> dict:
    """Paired A/B of cand vs base on the same items (same temperature).

    ``base_by_id`` may carry a precomputed base leg ({id: result}) so one
    epoch can reuse a single base measurement across several patch pairs.
    Hygiene: infra-signature trials are retried once when phantom
    (no-output), then excluded from the pair (both legs dropped).
    Returns wins/losses/margin + per-task detail; verdict left to caller.
    """
    if base_by_id is None:
        base = {str(r.get("id")): r for r in run_gate_leg(
            items, base_manual or "", cfg,
            os.path.join(out_dir, f"{tag}_base"), f"{tag}-base",
            temperature)}
    else:
        base = dict(base_by_id)
    cand = {str(r.get("id")): r for r in run_gate_leg(
        items, cand_manual, cfg, os.path.join(out_dir, f"{tag}_cand"),
        f"{tag}-cand", temperature)}


    for leg_name, leg in (("base", base), ("cand", cand)):
        retry_ids = [tid for tid, r in leg.items() if is_phantom(r)]
        if retry_ids:
            log(f"    [sb_v4 gate] {tag}/{leg_name}: phantom retry on "
                f"{len(retry_ids)} tasks")
            sub = [it for it in items if str(it.get("id")) in retry_ids]
            manual = base_manual if leg_name == "base" else cand_manual
            for r in run_gate_leg(sub, manual or "", cfg,
                                  os.path.join(out_dir,
                                               f"{tag}_{leg_name}_retry"),
                                  f"{tag}-{leg_name}-retry", temperature):
                leg[str(r.get("id"))] = r

    wins = losses = excluded = 0
    detail = []
    for it in items:
        tid = str(it.get("id"))
        b, c = base.get(tid), cand.get(tid)
        if b is None or c is None:
            excluded += 1
            continue
        if hygiene and (is_infra_failure(b) or is_infra_failure(c)
                        or is_phantom(b) or is_phantom(c)):
            excluded += 1
            detail.append({"id": tid, "pair": "excluded",
                           "base": failure_signature(b),
                           "cand": failure_signature(c)})
            continue
        bh, ch = int(b.get("hard") or 0), int(c.get("hard") or 0)
        if ch > bh:
            wins += 1
            detail.append({"id": tid, "pair": "win"})
        elif ch < bh:
            losses += 1
            detail.append({"id": tid, "pair": "loss"})
    return {"wins": wins, "losses": losses, "margin": wins - losses,
            "excluded": excluded, "n": len(items), "detail": detail,
            "base_hard": sum(int(r.get("hard") or 0) for r in base.values()),
            "cand_hard": sum(int(r.get("hard") or 0) for r in cand.values())}


def gate_verdict(gate: dict, min_margin: int, max_harm: int) -> tuple[bool, str]:
    if gate["margin"] >= min_margin and gate["losses"] <= max_harm:
        return True, (f"accept: +{gate['wins']}/-{gate['losses']} "
                      f"(margin {gate['margin']} ≥ {min_margin}, "
                      f"excluded {gate['excluded']}/{gate['n']})")
    return False, (f"reject: +{gate['wins']}/-{gate['losses']} "
                   f"(margin {gate['margin']} < {min_margin} or losses "
                   f"{gate['losses']} > {max_harm}, "
                   f"excluded {gate['excluded']}/{gate['n']})")


def train_evidence_verdict(val_gate: dict, train_gate: dict,
                           max_harm: int, train_min_margin: int = 2
                           ) -> tuple[bool, str]:
    """Implementation of train evidence verdict."""
    if val_gate["margin"] < 0 or val_gate["losses"] > max_harm:
        return False, (f"reject(train-evidence): val veto "
                       f"+{val_gate['wins']}/-{val_gate['losses']}")
    if train_gate["margin"] >= train_min_margin \
            and train_gate["losses"] <= max_harm:
        return True, (f"accept(train-evidence): val neutral "
                      f"+{val_gate['wins']}/-{val_gate['losses']}, "
                      f"train +{train_gate['wins']}/-{train_gate['losses']} "
                      f"(margin {train_gate['margin']} ≥ {train_min_margin})")
    return False, (f"reject(train-evidence): val neutral but train "
                   f"+{train_gate['wins']}/-{train_gate['losses']} "
                   f"(margin {train_gate['margin']} < {train_min_margin})")











def build_gate_pool(cfg, val_items, train_items,
                    exclude_ids: set[str] | None = None):
    """U1 (sb_gate_pool="val_plus_train"): one measurement universe =
    all val items + a deterministic train holdout (sorted by id, mining
    pool excluded so gate evidence never overlaps teacher material tasks
    this epoch). Returns (items, val_ids) — val_ids lets the caller keep
    the val subset's VETO power inside the combined verdict."""
    val_items = list(val_items or [])
    val_ids = {str(it.get("id")) for it in val_items}
    if str(getattr(cfg, "sb_gate_pool", "val")) != "val_plus_train":
        return val_items, val_ids
    excl = set(exclude_ids or set())
    n_train = int(getattr(cfg, "sb_gate_train_items", 48) or 48)


    holdout = sorted((it for it in (train_items or [])
                      if str(it.get("id")) not in excl),
                     key=lambda it: str(it.get("id")))[-n_train:]
    return val_items + holdout, val_ids


def combined_verdict(gate: dict, val_ids: set[str],
                     min_margin_combined: int,
                     max_harm: int,
                     dual_subset: bool = False) -> tuple[bool, str]:
    """Combined verdict."""
    v_wins = v_losses = 0
    t_wins = t_losses = 0
    for d in gate.get("detail", []):
        is_val = d.get("id") in val_ids
        if d.get("pair") == "win":
            v_wins += 1 if is_val else 0
            t_wins += 0 if is_val else 1
        elif d.get("pair") == "loss":
            v_losses += 1 if is_val else 0
            t_losses += 0 if is_val else 1
    v_margin = v_wins - v_losses
    t_margin = t_wins - t_losses
    losses_cap = max(max_harm, gate["wins"] // 2)
    tag = (f"combined +{gate['wins']}/-{gate['losses']} "
           f"(margin {gate['margin']}, excluded {gate['excluded']}/"
           f"{gate['n']}); val subset +{v_wins}/-{v_losses}"
           + (f"; train subset +{t_wins}/-{t_losses}"
              if dual_subset else ""))
    if v_margin < 0:
        return False, f"reject(combined): val veto — {tag}"




    if dual_subset and t_margin < 0:
        return False, f"reject(combined): train-subset veto — {tag}"
    if gate["margin"] >= min_margin_combined \
            and gate["losses"] <= losses_cap:
        return True, (f"accept(combined): {tag} — margin "
                      f"{gate['margin']} ≥ {min_margin_combined}, "
                      f"losses {gate['losses']} ≤ cap {losses_cap}")
    why = []
    if gate["margin"] < min_margin_combined:
        why.append(f"margin {gate['margin']} < {min_margin_combined}")
    if gate["losses"] > losses_cap:
        why.append(f"losses {gate['losses']} > cap {losses_cap}")
    return False, f"reject(combined): {tag} — {' and '.join(why)}"





def sb_manual_lint(manual: str, train_ids: set[str],
                   max_chars: int = 28000) -> str:
    """Implementation of sb manual lint."""
    t = (manual or "").strip()
    if not t:
        return "empty manual"



    scan = "\n".join(ln for ln in t.split("\n")
                     if not re.match(r"^\s*\[support:.*\]\s*$", ln))
    if len(t) > max_chars:
        return f"manual too long ({len(t)} > {max_chars} chars)"
    for m in _TASK_ID_RE.findall(scan):
        if m in train_ids:
            return f"mentions train task id {m} (hardcoding risk)"
    if "spreadsheet/" in scan:
        return "mentions a dataset path"
    if re.search(r"\b\d{6,}\b", scan):
        return "contains a golden-sized numeric literal"
    return ""



_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _rule_tokens(s: str) -> set[str]:
    return set(_TOKEN_RE.findall((s or "").lower()))


def jaccard(a: str, b: str) -> float:
    """Token-level Jaccard similarity between two rule texts."""
    ta, tb = _rule_tokens(a), _rule_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


_RULE_LINE_RE = re.compile(r"^-\s+\*\*(.+?)\*\*", re.MULTILINE)


def iter_manual_rules(manual: str) -> list[str]:
    """The rule texts of every '- **rule**' bullet in the manual."""
    return [m.group(1) for m in _RULE_LINE_RE.finditer(manual or "")]


def find_near_duplicate(rule: str, manual: str,
                        threshold: float = 0.6) -> tuple[str, float]:
    """Best-matching existing manual rule at or above the Jaccard
    threshold; returns (existing_rule, score) or ("", best_score)."""
    best_rule, best_score = "", 0.0
    for existing in iter_manual_rules(manual):
        s = jaccard(rule, existing)
        if s > best_score:
            best_rule, best_score = existing, s
    if best_score >= threshold:
        return best_rule, best_score
    return "", best_score


def rejection_memory_append(memory: list[dict], rule: str, reason: str,
                            cap: int = 20) -> list[dict]:
    """Append to the rejection ledger with Jaccard dedup (a re-rejection
    of a near-identical rule bumps the count instead of adding a row) and
    FIFO capping. Pure function; persistence is the caller's job."""
    gist = norm_text(rule)[:80]
    for entry in memory:
        if jaccard(rule, entry.get("rule", "")) >= 0.6:
            entry["count"] = int(entry.get("count", 1)) + 1
            entry["reason"] = reason[:120]
            return memory
    memory.append({"rule": gist, "reason": reason[:120], "count": 1})
    del memory[:-max(1, cap)]
    return memory




_PLACEHOLDER_RE = re.compile(r"\b(SHEET|COL[A-Z_]*|HEADER|ROW_START|"
                             r"ROW_END|total_row|value_col|key_col)\b")


def sb_example_lint(example: str, train_ids: set[str],
                    max_chars: int = 500) -> str:
    """Implementation of sb example lint."""
    t = (example or "").strip()
    if not t:
        return "empty example"
    if len(t) > max_chars:
        return f"example too long ({len(t)} > {max_chars} chars)"
    for m in _TASK_ID_RE.findall(t):
        if m in train_ids:
            return f"example mentions train task id {m}"
    if "spreadsheet/" in t or "spreadsheetbench" in t.lower():
        return "example mentions a dataset path"
    if _CELL_WRITE_RE.search(t):
        return "example has a hardcoded cell-value write"
    if re.search(r"\b\d{6,}\b", t):
        return "example contains a golden-sized numeric literal"
    return ""





def fuse_paired_margin(base_leg: list[dict], ckpt_leg: list[dict]
                       ) -> tuple[int, int, int]:
    """Fuse paired margin."""
    bb = {str(r.get("id")): int(r.get("hard") or 0) for r in base_leg}
    wins = losses = 0
    for r in ckpt_leg:
        tid = str(r.get("id"))
        if tid not in bb:
            continue
        ch = int(r.get("hard") or 0)
        if ch > bb[tid]:
            wins += 1
        elif ch < bb[tid]:
            losses += 1
    return wins - losses, wins, losses


def pick_delivery_candidate(start: str, best: str, last: str) -> tuple[str, str]:
    """Pick delivery candidate."""
    if norm_text(best) != norm_text(start):
        return best, ""
    if norm_text(last) != norm_text(start):
        return last, (" [v5.3: best==start under noisy absolute scores; "
                      "arbitrating the last evolved manual vs start]")
    return best, " (best identical to start)"




def group_clusters(patches: list[dict],
                   enabled: bool) -> list[list[dict]]:
    """U5: group patches by their `cluster` key (stable first-seen order).
    Disabled or empty keys → every patch is its own group (legacy)."""
    if not enabled:
        return [[p] for p in patches]
    groups: dict[str, list[dict]] = {}
    order: list[str] = []
    for p in patches:
        key = p.get("cluster") or f"__solo_{id(p)}"
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(p)
    return [groups[k] for k in order]
