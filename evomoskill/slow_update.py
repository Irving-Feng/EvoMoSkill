"""EvoMoSkill runtime utilities."""
from __future__ import annotations

import copy
import json
import os

from skillopt.model import chat_optimizer
from skillopt.utils import extract_json

from .library import Evidence, SkillLibrary, extract_protected_field, has_protected_field, replace_protected_field
from .prompts import load_prompt
from .rollout import fmt_trajectory, student_rollout
from .sampler import _task_type_of, stratified_subsample


def snapshot_dir(cfg, epoch: int) -> str:
    return os.path.join(cfg.out_root, "snapshots", f"slow_e{epoch:02d}")


def save_snapshot(lib: SkillLibrary, cfg, epoch: int) -> str:
    """Deep-copy the library and persist it under snapshots/slow_e<NN>/ (the
    clone's out_root is repointed, so save() writes only into the snapshot dir)."""
    snap = copy.deepcopy(lib)
    d = snapshot_dir(cfg, epoch)
    os.makedirs(d, exist_ok=True)
    snap.out_root = d
    snap._routed_dir = os.path.join(d, "routed")
    os.makedirs(snap._routed_dir, exist_ok=True)
    snap.save()
    return d


def load_snapshot(cfg, epoch: int, kmax: int) -> SkillLibrary | None:
    d = snapshot_dir(cfg, epoch)
    if not os.path.exists(os.path.join(d, "library.json")):
        return None
    try:
        return SkillLibrary.load_or_init(d, kmax)
    except Exception:
        return None




def build_comparison(results_prev: list[dict], results_curr: list[dict],
                     items: list[dict]) -> list[dict]:
    """Build comparison."""
    prev_by_id = {str(r["id"]): r for r in results_prev}
    curr_by_id = {str(r["id"]): r for r in results_curr}
    pairs: list[dict] = []
    for it in items:
        tid = str(it.get("id"))
        p, c = prev_by_id.get(tid, {}), curr_by_id.get(tid, {})
        pok, cok = bool(p.get("hard")), bool(c.get("hard"))
        if not pok and cok:
            cat = "improved"
        elif pok and not cok:
            cat = "regressed"
        elif not pok and not cok:
            cat = "persistent_fail"
        else:
            cat = "stable_success"
        pairs.append({
            "id": tid, "task_type": _task_type_of(it),
            "goal": str(it.get("task_description") or "")[:200],
            "category": cat,
            "prev_fail": str(p.get("fail_reason") or "")[:120],
            "curr_fail": str(c.get("fail_reason") or "")[:120],
        })
    return pairs


def _fmt_pairs_for_prompt(pairs: list[dict], prev_dir: str, curr_dir: str,
                          traj_cap: int = 4000) -> str:
    """Optimizer-readable comparison text. Trajectory excerpts only for the two
    problem categories (regressed / persistent_fail) — those are the ones the
    guidance must fix; successes just need a count."""
    order = [("regressed", "Regressions (prev PASS → curr FAIL) — HIGHEST PRIORITY"),
             ("persistent_fail", "Persistent failures (FAIL under both)"),
             ("improved", "Improvements (prev FAIL → curr PASS)"),
             ("stable_success", "Stable successes")]
    parts = []
    for cat, label in order:
        entries = [p for p in pairs if p["category"] == cat]
        lines = [f"### {label} — {len(entries)} task(s)"]
        for e in entries:
            lines.append(f"- [{e['task_type']}] {e['id']}: {e['goal']}")
            if e["category"] == "regressed" and e["curr_fail"]:
                lines.append(f"  curr fail: {e['curr_fail']}")
            if e["category"] == "persistent_fail":
                if e["prev_fail"]:
                    lines.append(f"  prev fail: {e['prev_fail']}")
                if e["curr_fail"]:
                    lines.append(f"  curr fail: {e['curr_fail']}")
            if cat in ("regressed", "persistent_fail"):
                for tag, d in (("previous-library", prev_dir), ("current-library", curr_dir)):
                    conv = _read_conversation(d, e["id"])
                    if conv:
                        traj = fmt_trajectory(conv)
                        if len(traj) > traj_cap:
                            half = traj_cap // 2
                            traj = traj[:half] + "\n...[middle elided]...\n" + traj[-half:]
                        lines.append(f"  {tag} trajectory excerpt:\n{traj}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _read_conversation(rollout_dir: str, task_id: str) -> list[dict]:
    path = os.path.join(rollout_dir, "predictions", str(task_id), "conversation.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f) or []
    except Exception:
        return []


def _norm_type(tt: str) -> str:
    t = str(tt or "").split("__")[-1]
    return t[:-len("_simple")] if t.endswith("_simple") else t


def _family_expert_map(lib: SkillLibrary) -> dict[str, str]:
    """normalized task family → active routed id (dominant support type)."""
    from collections import Counter, defaultdict
    sup: dict[str, Counter] = defaultdict(Counter)
    for a in lib.assignments:
        if a.get("routed_id"):
            sup[a["routed_id"]][_norm_type(a.get("task_type"))] += 1
    out: dict[str, str] = {}
    for r in lib.active:
        dom = sup.get(r.id)
        if dom:
            out.setdefault(dom.most_common(1)[0][0], r.id)
    return out


def _force_inject_guidance(lib: SkillLibrary, data: dict,
                           fam_map: dict[str, str], pairs: list[dict],
                           by_cat: dict, epoch: int) -> list[str]:
    """Force inject guidance."""
    written: list[str] = []
    shared_guidance = str(data.get("shared_guidance") or "").strip()
    if shared_guidance:
        lib.set_shared(replace_protected_field(lib.shared.content, "shared",
                                               shared_guidance),
                       Evidence(epoch=epoch, source_task_ids=[p["id"] for p in pairs],
                                lesson_texts=[], operator="slow_update",
                                note=f"categories={by_cat}"))
        written.append("shared")
    family_rules = data.get("family_rules") or {}
    if isinstance(family_rules, dict):
        for tt, rules in family_rules.items():
            rules = str(rules or "").strip()
            rid = fam_map.get(_norm_type(tt))
            if not rules or not rid:
                continue
            r = lib.by_id(rid)
            lib.replace_routed_content(
                rid, replace_protected_field(r.content, "routed", rules),
                r.route_card, r.signature_keywords,
                Evidence(epoch=epoch, source_task_ids=[p["id"] for p in pairs
                                                       if _norm_type(p["task_type"]) == _norm_type(tt)],
                         lesson_texts=[], operator="slow_update",
                         note=f"family={tt}"))
            written.append(rid)
    return written




def ensure_placeholders(lib: SkillLibrary, epoch: int) -> list[str]:
    """Ensure placeholders."""
    touched: list[str] = []
    if not has_protected_field(lib.shared.content, "shared"):
        lib.set_shared(replace_protected_field(lib.shared.content, "shared", ""),
                       Evidence(epoch=epoch, source_task_ids=[], lesson_texts=[],
                                operator="slow_update", note="placeholder"))
        touched.append("shared")
    for r in lib.active:
        if not has_protected_field(r.content, "routed"):
            lib.replace_routed_content(
                r.id, replace_protected_field(r.content, "routed", ""),
                r.route_card, r.signature_keywords,
                Evidence(epoch=epoch, source_task_ids=[], lesson_texts=[],
                         operator="slow_update", note="placeholder"))
            touched.append(r.id)
    return touched


def run_slow_update_cycle(trainer, epoch: int, epoch_dir: str,
                          roles: dict, rec: dict) -> None:
    """One slow-update cycle (see module docstring). Never raises out — a slow
    update failure must not kill the training epoch."""
    cfg = trainer.cfg
    lib = trainer.library
    every = max(1, int(getattr(cfg, "slow_update_every", 3)))
    prev_epoch = epoch - every

    try:
        prev_lib = load_snapshot(cfg, prev_epoch, lib.kmax)
        if prev_lib is None:


            touched = ensure_placeholders(lib, epoch)
            d = save_snapshot(lib, cfg, epoch)
            lib.save()
            rec["slow_update"] = {"status": "snapshot_only", "epoch": epoch,
                                  "placeholders": touched, "snapshot": d}
            print(f"  [epoch {epoch}] [slow update] first cycle — placeholders "
                  f"injected {touched}, snapshot saved (comparison starts e{epoch + every})",
                  flush=True)
            return


        pool = list(roles.get("discovery_full") or [])
        S = int(getattr(cfg, "slow_update_samples", 12))
        items = stratified_subsample(pool, min(S, len(pool)), seed=cfg.seed + epoch)
        if not items:
            rec["slow_update"] = {"status": "skip_no_items"}
            return


        prev_dir = os.path.join(epoch_dir, "slow_prev")
        curr_dir = os.path.join(epoch_dir, "slow_curr")
        print(f"  [epoch {epoch}] [slow update] double rollout: {len(items)} tasks "
              f"× 2 libraries (snapshot e{prev_epoch} vs current)", flush=True)
        res_prev = student_rollout(items, library=prev_lib, router=trainer.router,
                                   cfg=cfg, out_dir=prev_dir)
        res_curr = student_rollout(items, library=lib, router=trainer.router,
                                   cfg=cfg, out_dir=curr_dir)


        pairs = build_comparison(res_prev, res_curr, items)
        by_cat: dict[str, int] = {}
        for p in pairs:
            by_cat[p["category"]] = by_cat.get(p["category"], 0) + 1
        comparison_text = _fmt_pairs_for_prompt(pairs, prev_dir, curr_dir)


        fam_map = _family_expert_map(lib)
        prev_guidance = extract_protected_field(prev_lib.shared.content, "shared") or \
            "(none — first comparison)"
        expert_lines = "\n".join(
            f"- {r.id}: family={next((k for k, v in fam_map.items() if v == r.id), '?')} "
            f"card='{r.route_card}'" for r in lib.active)
        user = (
            f"## Library under comparison (1 shared manual + routed family experts)\n"
            f"{expert_lines}\n\n"
            f"## Previous-cycle SHARED manual (snapshot e{prev_epoch})\n"
            f"{prev_lib.shared.content[:6000]}\n\n"
            f"## Current SHARED manual\n{lib.shared.content[:6000]}\n\n"
            f"## Previous protected guidance (was active during this cycle — "
            f"reflect on what helped / backfired before rewriting it)\n"
            f"{prev_guidance}\n\n"
            f"## Longitudinal comparison — SAME {len(items)} tasks under both "
            f"libraries\nTotals: {by_cat}\n\n{comparison_text}"
        )
        resp, _ = chat_optimizer(system=load_prompt("slow_update"), user=user,
                                 max_completion_tokens=cfg.teach_max_tokens,
                                 retries=3, stage="slow_update")
        data = extract_json(resp)
        if not data:
            rec["slow_update"] = {"status": "optimizer_empty", "categories": by_cat}
            save_snapshot(lib, cfg, epoch)
            return












        if not getattr(cfg, "slow_update_gated", True):

            written = _force_inject_guidance(lib, data, fam_map, pairs, by_cat, epoch)
            d = save_snapshot(lib, cfg, epoch)
            lib.save()
            rec["slow_update"] = {"status": "injected", "epoch": epoch,
                                  "compared_to": prev_epoch, "categories": by_cat,
                                  "written": written, "snapshot": d,
                                  "reasoning": str(data.get("reasoning", ""))[:400]}
            print(f"  [epoch {epoch}] [slow update] categories={by_cat} → "
                  f"FORCE-INJECTED (no gate, P26 path): {written}", flush=True)
            return

        shared_guidance = str(data.get("shared_guidance") or "").strip()
        family_rules = data.get("family_rules") or {}
        fam_rules_norm: dict[str, str] = {}
        if isinstance(family_rules, dict):
            for tt, rules in family_rules.items():
                rules = str(rules or "").strip()
                if rules:
                    fam_rules_norm[_norm_type(tt)] = rules
        pending = {
            "status": "pending_gated",
            "produced_epoch": epoch,
            "compared_to": prev_epoch,
            "categories": by_cat,
            "shared_guidance": shared_guidance,
            "family_rules": fam_rules_norm,
            "reasoning": str(data.get("reasoning", ""))[:400],
        }
        pending_path = os.path.join(cfg.out_root, "slow_pending.json")
        with open(pending_path, "w", encoding="utf-8") as f:
            json.dump(pending, f, ensure_ascii=False, indent=2)
        d = save_snapshot(lib, cfg, epoch)
        lib.save()
        n_fam = len(fam_rules_norm)
        rec["slow_update"] = {"status": "pending_gated", "epoch": epoch,
                              "compared_to": prev_epoch, "categories": by_cat,
                              "shared_guidance": bool(shared_guidance),
                              "family_rules": n_fam, "snapshot": d,
                              "pending_path": pending_path,
                              "reasoning": pending["reasoning"]}
        print(f"  [epoch {epoch}] [slow update] categories={by_cat} → guidance "
              f"STAGED (shared={bool(shared_guidance)}, families={n_fam}) for the "
              f"next epoch's fused gate (B6: no force-inject)", flush=True)
    except Exception as e:  # noqa: BLE001 — never kill the epoch over a slow update
        import traceback
        traceback.print_exc()
        rec["slow_update"] = {"status": "error", "error": str(e)}
