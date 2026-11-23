"""EvoMoSkill structural operators (§8) + periodic whole-lib audit (§6.4).

Operators: Birth / Rewrite (handled inline by the teach+gate path) plus the
audit-driven structural ones: Promote, Demote, Merge, Split, Retire.

Each audit nomination is LLM-proposed (§6.4 'slow whole-lib audit'), then
verified by a frozen-snapshot source-isolated structural gate, and committed
only on a non-negative conservative utility delta (atomic, else rollback).
Where the idea calls for PIECE-level moves (promote/demote a fragment), we
use a teacher LLM call to produce the two resulting whole bodies (the
fragment boundary is learned, not predefined) — this is the free-form-body
principle (§4.4) applied to governance.
"""
from __future__ import annotations

import json
import os

from skillopt.model import chat_optimizer
from skillopt.utils import compute_score, extract_json

from .bench import env_word as _env_word
from .gate import _cost_delta, _lcb, _mean, _paired_deltas, _per_type_check, _run_fresh_env
from .library import Evidence, SkillLibrary
from .prompts import load_prompt
from .rollout import build_env_for_items, close_env, rollout_on_env, student_rollout
from .router import Router


def _goal_of(item: dict) -> str:
    return str(item.get("task_description") or item.get("task_desc") or item.get("id") or "")


def _is_protected(library: SkillLibrary, tid: str, epoch: int, cfg) -> bool:
    """Implementation of is protected."""
    if not getattr(cfg, "guard_high_traffic", False):
        return False
    r = library.by_id(tid)
    return bool(r is not None and r.status == "active"
                and r.routing_hits > getattr(cfg, "guard_min_hits", 50)
                and r.gate_accepts > 0 and r.born_epoch < epoch)


def _pick_merge_survivor(library: SkillLibrary, targets: list[str],
                         nom: dict) -> tuple[str, str]:
    """Implementation of pick merge survivor."""
    a_id, b_id = targets[0], targets[1]
    surv = nom.get("survivor_id")
    if surv in (a_id, b_id):
        return surv, (b_id if surv == a_id else a_id)
    a, b = library.by_id(a_id), library.by_id(b_id)

    def key(r):
        return ((r.routing_hits if r else 0), (r.gate_accepts if r else 0),
                -(r.born_epoch if r else 0))
    if key(a) >= key(b):
        return a_id, b_id
    return b_id, a_id




def run_audit(library: SkillLibrary, cfg, epoch: int) -> list[dict]:
    """LLM-driven slow whole-lib audit → operator nominations."""
    if library.K == 0 and not library.shared.content:
        return []
    system = load_prompt("audit")
    shared_block = (f"Shared (v{library.shared.version}, {library.shared_tokens()} tok):\n"
                    f"{library.shared.content[:3000]}" if library.shared.content
                    else "Shared: (empty)")
    routed_block = []
    for r in library.active:
        prot = " [PROTECTED — high routing traffic; do NOT nominate merge/retire on this id]" \
            if _is_protected(library, r.id, epoch, cfg) else ""
        routed_block.append(
            f"- id={r.id} card='{r.route_card}' support={len(r.support_task_ids)} "
            f"hits={r.routing_hits} accepts={r.gate_accepts} rejects={r.gate_rejects} "
            f"v={r.version} sig={r.signature_keywords}{prot}\n  excerpt: {r.content[:400]}")
    user = (f"## Shared Skill\n{shared_block}\n\n"
            f"## Routed Experts ({library.K} active, {len(library.dormant)} dormant)\n"
            + "\n".join(routed_block) + "\n\nNominate operators.")
    try:
        resp, _ = chat_optimizer(system=system, user=user,
                                 max_completion_tokens=4096, retries=3, stage="audit")
        data = extract_json(resp)
    except Exception:
        return []
    return (data.get("nominations", []) if data else [])[:6]




def _edit_bodies(prompt_kind: str, user: str, cfg) -> dict:
    system = load_prompt("teach_rewrite")
    try:
        resp, _ = chat_optimizer(system=system, user=user,
                                 max_completion_tokens=cfg.teach_max_tokens,
                                 retries=3, stage=f"op_{prompt_kind}")
        data = extract_json(resp)
    except Exception:
        return {}
    return data or {}


def _split_bodies(src_id: str, library: SkillLibrary, cfg, rationale: str) -> dict | None:
    r = library.by_id(src_id)
    if r is None:
        return None
    user = (f"## Channel\nkind=routed id={src_id} (SPLIT)\n"
            f"current content:\n{r.content[:6000]}\n"
            f"route_card: {r.route_card}\n\n"
            f"## Reason for split\n{rationale}\n\n"
            f"## Environment Spec\n{_env_word()} text agent; <action>...</action> per turn.\n\n"
            f"Produce TWO complete bodies: new_content (expert A) and a second body "
            f"as 'new_content_b', each with its own route_card and signature_keywords. "
            f"Output JSON: {{new_content, route_card, signature_keywords, "
            f"new_content_b, route_card_b, signature_keywords_b, change_summary}}.")
    d = _edit_bodies("split", user, cfg)
    if not d.get("new_content") or not d.get("new_content_b"):
        return None
    return d


def _merge_bodies(keep_id: str, drop_id: str, library: SkillLibrary, cfg,
                  rationale: str) -> dict | None:
    """Implementation of merge bodies."""
    a = library.by_id(keep_id)
    b = library.by_id(drop_id)
    if a is None or b is None:
        return None
    user = (f"## Channel\nkind=routed (MERGE: {drop_id} is absorbed INTO {keep_id}; "
            f"{keep_id} survives with its identity, route_card and routing traffic)\n"
            f"survivor content ({keep_id}):\n{a.content[:4000]}\n\n"
            f"absorbed content ({drop_id}):\n{b.content[:4000]}\n\n"
            f"## Reason for merge\n{rationale}\n\n"
            f"## Environment Spec\n{_env_word()} text agent.\n\n"
            f"Produce ONE merged body (new_content) for the SURVIVOR {keep_id} that "
            f"integrates whatever is genuinely useful from {drop_id} and drops "
            f"duplicates. The survivor's route_card stays FIXED as "
            f"'{a.route_card}' — the merged body MUST stay consistent with that card. "
            f"Keep it a LEAN routed recipe, not an essay. Also return change_summary.")
    d = _edit_bodies("merge", user, cfg)
    if not d.get("new_content"):
        return None
    return d


def _promote_body(rid: str, library: SkillLibrary, cfg, rationale: str) -> dict | None:
    r = library.by_id(rid)
    if r is None:
        return None
    user = (f"## Channel\nkind=shared (PROMOTE from {rid})\n"
            f"current shared:\n{library.shared.content[:4000] or '(empty)'}\n\n"
            f"candidate routed content to promote:\n{r.content[:4000]}\n"
            f"route_card: {r.route_card}\n\n## Reason\n{rationale}\n\n"
            f"Produce ONE new shared body (new_content) integrating the broadly-useful "
            f"parts, + a trimmed routed body for {rid} (new_content_b, route_card_b, "
            f"signature_keywords_b) keeping only what is NOT in shared. JSON keys: "
            f"new_content, new_content_b, route_card_b, signature_keywords_b, change_summary.")
    d = _edit_bodies("promote", user, cfg)
    if not d.get("new_content"):
        return None
    return d


def _demote_body(library: SkillLibrary, cfg, rationale: str) -> dict | None:
    user = (f"## Channel\nkind=routed (DEMOTE from shared)\n"
            f"current shared:\n{library.shared.content[:5000]}\n\n## Reason\n{rationale}\n\n"
            f"Produce: new shared body (new_content, keep only broadly-useful parts) and "
            f"a new routed body (new_content_b, route_card_b, signature_keywords_b) for "
            f"the demoted piece. JSON: new_content, new_content_b, route_card_b, "
            f"signature_keywords_b, change_summary.")
    d = _edit_bodies("demote", user, cfg)
    if not d.get("new_content") or not d.get("new_content_b"):
        return None
    return d




def _verify_structural(library: SkillLibrary, clone: SkillLibrary, cfg, router: Router,
                       roles: dict, epoch_dir: str, name: str, delta_K: int = 0,
                       anchor_env=None) -> tuple[bool, dict]:
    """Run anchor gate: clone vs frozen L^(e). Accept iff V_LCB >= 0 (no regression).

    If ``anchor_env`` (a pre-built env for the anchor items' gamefiles) is
    supplied, the clone rollout REUSES it via reset+rerun instead of rebuilding a
    fresh 48-process env — env-init (the per-process 8810 world-index scan) is the
    dominant cost of an audit operator candidate, so reusing one env across all
    nominations in an audit cuts N env-rebuilds down to 0 (plus the one the gate
    already built). The old anchor results are reused from the gate's cache.
    """
    anchor = roles["anchor"]
    old_results = []
    if getattr(cfg, "gate_fused", False) and getattr(cfg, "gate_baseline_memo", False):






        from .baseline_store import BaselineStore
        store = BaselineStore(library.out_root)
        valid, missing = store.valid_for(library, anchor)
        old_results = list(valid.values())
        if missing:
            try:
                epoch = int(os.path.basename(epoch_dir.rstrip("/")).lstrip("e") or 0)
            except ValueError:
                epoch = 0
            miss = _run_fresh_env(missing, library, router, cfg,
                                  os.path.join(epoch_dir, f"{name}_old_fill"))
            store.record_run(library, miss, epoch, tasks=missing)
            old_results = old_results + list(miss)
    else:
        old_cache = os.path.join(epoch_dir, "old_anchor", "results.jsonl")
        if os.path.exists(old_cache):
            with open(old_cache) as f:
                for line in f:
                    try:
                        old_results.append(json.loads(line))
                    except Exception:
                        pass
    if not old_results:
        old_results = student_rollout(anchor, library=library, router=router, cfg=cfg,
                                     out_dir=os.path.join(epoch_dir, f"{name}_old"))
    new_out = os.path.join(epoch_dir, f"{name}_new")
    if anchor_env is not None:
        new_results = rollout_on_env(anchor_env, anchor, library=clone, router=router,
                                     cfg=cfg, out_dir=new_out)
    else:
        new_results = student_rollout(anchor, library=clone, router=router, cfg=cfg,
                                     out_dir=new_out)
    deltas = _paired_deltas(old_results, new_results)
    cd = _cost_delta(library, clone, cfg, delta_K=delta_K)
    lcb = _lcb(deltas, cfg.z_score(), cd, cfg.beta_token)





    per_type_ok, per_type = True, {}
    if getattr(cfg, "gate_per_type", False):
        per_type_ok, per_type = _per_type_check(
            anchor, old_results, new_results, getattr(cfg, "per_type_tol_tasks", 1))
    ok = (lcb >= 0) and per_type_ok
    rep = {"name": name, "n": len(anchor), "delta_mean": _mean(deltas),
           "lcb": lcb, "cost_delta": cd, "delta_K": delta_K,
           "anchor_old": round(compute_score(old_results)[0], 4),
           "anchor_new": round(compute_score(new_results)[0], 4),
           "per_type_ok": per_type_ok, "per_type": per_type}
    return (ok, rep)




def apply_nominations(library: SkillLibrary, nominations: list[dict], cfg, router: Router,
                      roles: dict, epoch: int, epoch_dir: str) -> list[dict]:
    """Apply each audit nomination behind a structural gate; commit only if accepted.

    env-reuse: build ONE anchor env (for the anchor pool's gamefiles) and reuse it
    for every operator candidate's clone rollout (reset+rerun), instead of letting
    each _verify_structural rebuild a fresh 48-process env (each rebuild scans 8810
    world files per process). The old anchor results are reused from the gate cache.
    """
    log: list[dict] = []
    anchor = roles.get("anchor") or []
    anchor_env = None
    env_owned = False
    if anchor:
        try:
            anchor_env = build_env_for_items(anchor, len(anchor), cfg.seed)
            env_owned = True
        except Exception:  # noqa: BLE001 — fall back to per-candidate rebuild
            anchor_env = None
    try:
        for nom in nominations:
            op = str(nom.get("operator", "")).lower()
            targets = nom.get("target_ids", []) or []
            rationale = nom.get("rationale", "")
            try:
                if op == "retire" and targets:
                    tid = targets[0]

                    if _is_protected(library, tid, epoch, cfg):
                        r = library.by_id(tid)
                        log.append({"op": "retire", "committed": False, "guarded": True,
                                    "target": tid, "hits": r.routing_hits,
                                    "reason": "protected high-traffic expert"})
                        continue
                    clone = library.eval_clone()
                    clone.retire(tid, epoch, reason=rationale)
                    ok, rep = _verify_structural(library, clone, cfg, router, roles,
                                                 epoch_dir, f"retire_{tid}", delta_K=-1,
                                                 anchor_env=anchor_env)
                    if ok:
                        library.retire(tid, epoch, reason=rationale)
                        log.append({**rep, "op": "retire", "committed": True})
                    else:
                        log.append({**rep, "op": "retire", "committed": False})

                elif op == "merge" and len(targets) >= 2:



                    guarded = [t for t in targets[:2]
                               if _is_protected(library, t, epoch, cfg)]
                    if guarded:
                        log.append({"op": "merge", "committed": False, "guarded": True,
                                    "targets": targets[:2], "protected": guarded,
                                    "reason": "protected high-traffic expert in merge"})
                        continue


                    keep_id, drop_id = _pick_merge_survivor(library, targets, nom)
                    d = _merge_bodies(keep_id, drop_id, library, cfg, rationale)
                    if not d:
                        continue
                    clone = library.eval_clone(routed_overrides={keep_id: {
                        "content": d["new_content"]}})
                    clone.retire(drop_id, epoch, reason=f"merge into {keep_id}")
                    ok, rep = _verify_structural(library, clone, cfg, router, roles,
                                                 epoch_dir, f"merge_{keep_id}_absorbs_{drop_id}",
                                                 delta_K=-1, anchor_env=anchor_env)
                    if ok:
                        ev = Evidence(epoch=epoch, source_task_ids=[], lesson_texts=[rationale],
                                      gate_delta=rep.get("delta_mean", 0.0), operator="merge")
                        library.merge_into(keep_id, drop_id, d["new_content"], ev)
                        log.append({**rep, "op": "merge", "committed": True,
                                    "survivor": keep_id, "absorbed": drop_id})
                    else:
                        log.append({**rep, "op": "merge", "committed": False,
                                    "survivor": keep_id, "absorbed": drop_id})

                elif op == "split" and targets:
                    tid = targets[0]

                    if not library.capacity_available():
                        log.append({"op": "split", "committed": False, "target": tid,
                                    "reason": "at kmax capacity; split skipped"})
                        continue
                    d = _split_bodies(tid, library, cfg, rationale)
                    if not d:
                        continue
                    nid = library.next_id()
                    clone = library.eval_clone(add_routed=[{
                        "id": nid, "content": d["new_content_b"],
                        "route_card": d.get("route_card_b", ""),
                        "signature_keywords": d.get("signature_keywords_b", [])}],
                        routed_overrides={tid: {
                            "content": d["new_content"], "route_card": d.get("route_card", ""),
                            "signature_keywords": d.get("signature_keywords", [])}})
                    ok, rep = _verify_structural(library, clone, cfg, router, roles,
                                                 epoch_dir, f"split_{tid}", delta_K=1,
                                                 anchor_env=anchor_env)
                    if ok:
                        ev = Evidence(epoch=epoch, source_task_ids=[], lesson_texts=[rationale],
                                      gate_delta=rep.get("delta_mean", 0.0), operator="split")
                        library.split(tid, nid, d["new_content"], d["new_content_b"],
                                      d.get("route_card", ""), d.get("route_card_b", ""),
                                      d.get("signature_keywords", []),
                                      d.get("signature_keywords_b", []), ev)
                        log.append({**rep, "op": "split", "committed": True, "new_id": nid})
                    else:
                        log.append({**rep, "op": "split", "committed": False})

                elif op == "promote" and targets:
                    d = _promote_body(targets[0], library, cfg, rationale)
                    if not d:
                        continue
                    clone = library.eval_clone(shared_override=d["new_content"],
                                               routed_overrides={targets[0]: {
                                                   "content": d.get("new_content_b", ""),
                                                   "route_card": d.get("route_card_b", ""),
                                                   "signature_keywords": d.get("signature_keywords_b", [])}})
                    ok, rep = _verify_structural(library, clone, cfg, router, roles,
                                                 epoch_dir, f"promote_{targets[0]}", delta_K=0,
                                                 anchor_env=anchor_env)
                    if ok:
                        ev = Evidence(epoch=epoch, source_task_ids=[], lesson_texts=[rationale],
                                      gate_delta=rep.get("delta_mean", 0.0), operator="promote")
                        library.set_shared(d["new_content"], ev)
                        r = library.by_id(targets[0])
                        if r is not None and d.get("new_content_b") is not None:
                            library.replace_routed_content(targets[0], d["new_content_b"],
                                                          d.get("route_card_b", ""),
                                                          d.get("signature_keywords_b", []),
                                                          Evidence(epoch=epoch, operator="promote_trim"))
                        log.append({**rep, "op": "promote", "committed": True})
                    else:
                        log.append({**rep, "op": "promote", "committed": False})

                elif op == "demote":
                    d = _demote_body(library, cfg, rationale)
                    if not d:
                        continue
                    nid = library.next_id()
                    clone = library.eval_clone(shared_override=d["new_content"],
                                               add_routed=[{"id": nid, "content": d["new_content_b"],
                                                            "route_card": d.get("route_card_b", ""),
                                                            "signature_keywords": d.get("signature_keywords_b", [])}])
                    ok, rep = _verify_structural(library, clone, cfg, router, roles,
                                                 epoch_dir, f"demote_{nid}", delta_K=1,
                                                 anchor_env=anchor_env)
                    if ok:
                        ev = Evidence(epoch=epoch, source_task_ids=[], lesson_texts=[rationale],
                                      gate_delta=rep.get("delta_mean", 0.0), operator="demote")
                        library.set_shared(d["new_content"], ev)
                        sk = library.RoutedSkill if False else None
                        from .library import RoutedSkill
                        sk = RoutedSkill(id=nid, content=d["new_content_b"],
                                         route_card=d.get("route_card_b", ""),
                                         signature_keywords=d.get("signature_keywords_b", []),
                                         born_epoch=epoch)
                        sk.add_evidence(ev)
                        sk.record_lineage("demote", epoch, from_shared=True)
                        library.add_routed(sk)
                        log.append({**rep, "op": "demote", "committed": True, "new_id": nid})
                    else:
                        log.append({**rep, "op": "demote", "committed": False})
            except Exception as e:  # noqa: BLE001
                log.append({"op": op, "error": str(e), "committed": False})
    finally:
        if env_owned and anchor_env is not None:
            close_env(anchor_env)
    library.save()
    return log
