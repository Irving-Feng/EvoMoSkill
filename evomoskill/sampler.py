"""EvoMoSkill sampler — Channel-Cycle data scheduling (§6).

Implements:
  - §6.2 cold-start coverage sampling (token-Jaccard farthest-first — no embedder,
    no predefined task categories; the embedding is only to make the first batch
    diverse, not to define expert semantics).
  - §6.3 multi-expert training: round-robin select q channels; per-channel budget
        b_k = b_min + (B - B0 - q*b_min) * u_k^alpha / sum(u_j^alpha),  0<alpha<1.
  - §6.5 data-role isolation: per-epoch Discovery / Gate / Anchor split + a fixed
        Audit split; the test set never participates in writing/routing/capacity.
  - discovery pool = tasks the router currently explains poorly (low claim score).
"""
from __future__ import annotations

import os
import random
import re
from typing import Any

from .library import SkillLibrary, tokenize


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def coverage_cold_start(items: list[dict], n: int, seed: int = 42) -> list[dict]:
    """Farthest-first selection on task-description token sets (§6.2).

    Guarantees the first batch is diverse (lowers the chance of one task kind
    dominating cold start). Does NOT cluster into expert categories.
    """
    if len(items) <= n:
        return list(items)
    rng = random.Random(seed)
    pool = list(items)
    rng.shuffle(pool)
    chosen = [pool[0]]
    chosen_toks = [tokenize(_desc_of(pool[0]))]
    remaining = pool[1:]
    while len(chosen) < n and remaining:
        best_idx, best_d = 0, -1.0
        for i, it in enumerate(remaining):
            toks = tokenize(_desc_of(it))

            sim = max(_jaccard(toks, ct) for ct in chosen_toks)
            d = 1.0 - sim
            if d > best_d:
                best_d, best_idx = d, i
        pick = remaining.pop(best_idx)
        chosen.append(pick)
        chosen_toks.append(tokenize(_desc_of(pick)))
    return chosen


def _desc_of(item: dict) -> str:
    return str(item.get("task_description") or item.get("task_desc") or
               item.get("id") or "")


def claim_score(goal: str, library: SkillLibrary) -> float:
    """How well the current library explains a task (for the discovery pool).

    Max signature-keyword overlap with any active expert (lexical proxy for
    router confidence). Low score → unclaimed → goes to the discovery pool.
    """
    toks = tokenize(goal)
    if not toks or not library.active:
        return 0.0
    best = 0.0
    for r in library.active:
        sig = r.signature_keywords or []
        if not sig:
            continue
        hits = sum(1 for kw in sig if all(t in toks for t in kw.split()))
        best = max(best, hits / max(1, len(sig)))
    return best


def _task_type_of(item: dict) -> str:
    """ALF items carry a `task_type` (e.g. pick_and_place_simple); stratify on it.

    Falls back to a sentinel bucket so items without a type are not dropped.
    """
    return str(item.get("task_type") or item.get("family") or "_unknown_")


def stratified_fixed_split(
    items: list[dict], gate_per_type: int, anchor_per_type: int,
) -> tuple[list[dict], list[dict]]:
    """Stratified fixed split."""
    buckets: dict[str, list[dict]] = {}
    for it in items:
        buckets.setdefault(_task_type_of(it), []).append(it)
    gate, anchor = [], []
    for t in sorted(buckets):
        row = sorted(buckets[t], key=lambda x: str(x.get("id", "")))
        gate.extend(row[:gate_per_type])
        anchor.extend(row[gate_per_type:gate_per_type + anchor_per_type])
    return gate, anchor


def stratified_subsample(pool: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Draw n tasks from pool, as even as possible across task types (§6.5 uniform)."""
    if n >= len(pool):
        return list(pool)
    buckets: dict[str, list[dict]] = {}
    for it in pool:
        buckets.setdefault(_task_type_of(it), []).append(it)
    rng = random.Random(seed)
    out: list[dict] = []
    types = sorted(buckets)
    base = n // len(types)
    extra = n - base * len(types)
    order = list(types)
    rng.shuffle(order)
    for i, t in enumerate(order):
        take = base + (1 if i < extra else 0)
        row = list(buckets[t])
        rng.shuffle(row)
        out.extend(row[:take])
    return out


def _norm_family(tt: str) -> str:
    """Normalize family naming across the two sources: items.json uses the
    gamefile-path token (``pick_and_place_simple``) while the env's
    ``_get_task_type`` (hence router assignments) uses the TASKS constant
    (``pick_and_place``). The other five families already agree."""
    t = str(tt or "").split("__")[-1]
    return t[:-len("_simple")] if t.endswith("_simple") else t













_TWO_OBJ_ALIASES = frozenset({"pick_two_obj", "pick_two_obj_and_place"})


def family_alias(fam: str) -> frozenset:
    """Implementation of family alias."""
    f = _norm_family(fam)
    if f in _TWO_OBJ_ALIASES:
        return _TWO_OBJ_ALIASES
    return frozenset({f}) if f else frozenset()


def alias_get(d: dict, fam: str, default=None):
    """Implementation of alias get."""
    for k in family_alias(fam):
        if k in d:
            return d[k]
    return default


def alias_in(fam: str, *names: str) -> bool:
    """Implementation of alias in."""
    als = family_alias(fam)
    return any(str(n) in als for n in names)


def same_family(a: str, b: str) -> bool:
    """Implementation of same family."""
    return bool(family_alias(a) & family_alias(b))


def family_subset(pool: list[dict], task_type: str, n_family: int = 8,
                  n_extra: int = 8, seed: int = 0) -> list[dict]:
    """Implementation of family subset."""
    want = family_alias(task_type)
    fam = [it for it in pool if _norm_family(_task_type_of(it)) in want]
    others = [it for it in pool if _norm_family(_task_type_of(it)) not in want]
    rng = random.Random(seed)
    rng.shuffle(fam)
    rng.shuffle(others)
    return fam[:n_family] + others[:n_extra]


def _scene_layout_of(item: dict) -> str:
    """Implementation of scene layout of."""
    gf = str(item.get("gamefile") or "")
    scene = os.path.basename(os.path.dirname(os.path.dirname(gf)))
    m = re.search(r"(\d+)$", scene)
    return m.group(1) if m else scene


def family_measure_set(train_items: list[dict], family: str, epoch: int, cfg,
                       *, anchor_items: list[dict],
                       exclude_ids: set[str] | None = None) -> dict:
    """Family measure set."""
    want = family_alias(family)
    n_anchor = max(1, int(getattr(cfg, "ratchet_anchor_n", 8)))
    n_rot = max(0, int(getattr(cfg, "ratchet_rotating_n", 8)))
    excl = set(exclude_ids or set())
    anchors = [it for it in anchor_items
               if _norm_family(_task_type_of(it)) in want][:n_anchor]
    anchor_ids = {str(it["id"]) for it in anchors}
    pool = [it for it in train_items
            if _norm_family(_task_type_of(it)) in want
            and str(it["id"]) not in excl
            and str(it["id"]) not in anchor_ids]
    if getattr(cfg, "v12_measure_upgrade", False) and getattr(
            cfg, "v12_full_pool_measure", False):









        return {"anchor": anchors, "rotating": [], "rotating_b": [],
                "all": anchors + pool}
    rng = random.Random(int(getattr(cfg, "seed", 42)) + epoch * 7919)
    _v11_rot = bool(getattr(cfg, "v11_coverage_first", False)
                    and getattr(cfg, "v11_measure_rotation", True))
    if _v11_rot:







        if n_rot and pool:
            start = (epoch * n_rot) % len(pool)
            rotating = [pool[(start + i) % len(pool)]
                        for i in range(min(n_rot, len(pool)))]
        else:
            rotating = []
    else:
        rng.shuffle(pool)
        rotating = pool[:n_rot]
    out = {"anchor": anchors, "rotating": rotating, "rotating_b": []}
    if getattr(cfg, "finals_three_groups", True):
        n_rotb = max(0, int(getattr(cfg, "ratchet_rotating_b_n", 8)))
        if _v11_rot:







            reserve = max(0, int(getattr(cfg, "v11_measure_rotb_reserve", 2)))
            n_rotb = min(n_rotb,
                         max(0, len(pool) - len(rotating) - reserve))
        rot_a_ids = {str(it["id"]) for it in rotating}
        pool_b = [it for it in pool if str(it["id"]) not in rot_a_ids]
        if n_rotb:
            used_scenes = {_scene_layout_of(it) for it in anchors + rotating}
            fresh = [it for it in pool_b
                     if _scene_layout_of(it) not in used_scenes]
            pick_from = fresh if len(fresh) >= n_rotb else pool_b
            if len(fresh) < n_rotb:
                print(f"    [measure] {family}: only {len(fresh)} rotB tasks on "
                      f"unused scenes — topping up from occupied scenes",
                      flush=True)
            rng_b = random.Random(int(getattr(cfg, "seed", 42))
                                  + epoch * 7919 + 104729)
            rng_b.shuffle(pick_from)
            out["rotating_b"] = pick_from[:n_rotb]
    out["all"] = anchors + rotating + out["rotating_b"]
    return out


def global_rotating_set(train_items: list[dict], epoch: int, cfg, *,
                        exclude_ids: set[str] | None = None,
                        n: int | None = None) -> list[dict]:
    """Implementation of global rotating set."""
    n = n or int(getattr(cfg, "ratchet_shared_n", 24))
    excl = set(exclude_ids or set())
    pool = [it for it in train_items if str(it["id"]) not in excl]
    seed = int(getattr(cfg, "seed", 42)) + epoch * 7919
    return stratified_subsample(pool, n, seed=seed)


def build_roles(
    train_items: list[dict], cfg, epoch: int, *,
    fixed_gate: list[dict] | None = None, fixed_anchor: list[dict] | None = None,
    train_exclude_ids: set[str] | None = None,
) -> dict[str, list[dict]]:
    """Implementation of build roles."""

    audit_rng = random.Random(cfg.seed)
    audit_n = max(cfg.m_gate, int(0.1 * len(train_items)))
    audit_pool = audit_rng.sample(train_items, min(audit_n, len(train_items)))
    audit_ids = {str(it["id"]) for it in audit_pool}
    rest = [it for it in train_items if str(it["id"]) not in audit_ids]

    if fixed_gate is not None and fixed_anchor is not None:

        if train_exclude_ids:
            rest = [it for it in rest if str(it["id"]) not in train_exclude_ids]
        return {
            "audit": audit_pool,
            "gate": list(fixed_gate),
            "anchor": list(fixed_anchor),
            "discovery_full": rest,
        }


    rng = random.Random(cfg.seed + epoch * 7919)
    gate_n = max(cfg.gate_tasks_per_candidate, int(0.2 * len(rest)))
    anchor_n = max(cfg.anchor_tasks, int(0.1 * len(rest)))
    pool = list(rest)
    rng.shuffle(pool)
    gate_pool = pool[:gate_n]
    anchor_pool = pool[gate_n:gate_n + anchor_n]
    discovery_pool_full = pool[gate_n + anchor_n:]
    return {
        "audit": audit_pool,
        "gate": gate_pool,
        "anchor": anchor_pool,
        "discovery_full": discovery_pool_full,
    }


def _split_train_roles(train_items: list[dict], cfg, epoch: int):
    """Back-compat shim: legacy per-epoch random partition (no fixed val gate)."""
    return build_roles(train_items, cfg, epoch)


def channel_cycle_sample(
    library: SkillLibrary,
    train_items: list[dict],
    cfg,
    epoch: int,
    *,
    router=None,
    residuals: dict[str, int] | None = None,
    roles: dict[str, list[dict]] | None = None,
) -> dict[str, Any]:
    """Build one mini-epoch's data plan.

    Returns a dict with:
      - ``selected_channels``: list of routed_ids to update this epoch (size q)
      - ``channel_samples``: {routed_id: [items]} (budget b_k each)
      - ``discovery_items``: unclaimed-pool items (budget B0)
      - ``roles``: the Discovery/Gate/Anchor/Audit partition of train
      - ``all_discovery_items``: the union fed to student rollout + analyzer

    If ``roles`` is supplied (built by the trainer with a fixed val gate), it is
    reused verbatim — Gate/Anchor come from val24, Discovery from train minus audit.
    """
    roles = roles if roles is not None else _split_train_roles(train_items, cfg, epoch)
    B = cfg.batch_size
    B0 = cfg.discovery_budget
    q = cfg.q_channels












    active = library.active
    selected: list[str] = []
    if active:
        residuals = residuals or {}
        u_all = {r.id: max(0, residuals.get(r.id, 0)) for r in active}
        if cfg.select_by_residual and any(v > 0 for v in u_all.values()):
            ranked = sorted(active, key=lambda r: (-(u_all[r.id] ** cfg.alpha),
                                                   r.last_epoch, r.id))
            selected = [r.id for r in ranked[:q]]
        else:
            order = sorted(active, key=lambda r: (r.last_epoch, r.id))
            for i in range(q):
                selected.append(order[i % len(order)].id)



        cov = max(1, getattr(cfg, "coverage_every", 4))
        stale = sorted((r for r in active
                        if r.id not in selected and epoch - r.last_epoch >= cov),
                       key=lambda r: (r.last_epoch, r.id))
        for r in stale:
            if len(selected) < q:
                selected.append(r.id)
            else:
                selected[-1] = r.id
                break


    residuals = residuals or {}
    u = {rid: max(0, residuals.get(rid, 0)) for rid in selected}
    u_sum = sum(v ** cfg.alpha for v in u.values())
    budget_for_channels = max(0, B - B0 - q * cfg.b_min)
    channel_budgets: dict[str, int] = {}
    for rid in selected:
        if u_sum > 0 and u[rid] > 0:
            extra = budget_for_channels * (u[rid] ** cfg.alpha) / u_sum
        else:
            extra = budget_for_channels / max(1, len(selected))
        channel_budgets[rid] = cfg.b_min + int(round(extra))

    total_ch = sum(channel_budgets.values())
    target_ch = max(0, B - B0)
    if total_ch > 0:
        scale = target_ch / total_ch
        channel_budgets = {rid: max(cfg.b_min, int(round(v * scale)))
                           for rid, v in channel_budgets.items()}


    channel_samples: dict[str, list[dict]] = {}
    discovery_full = list(roles["discovery_full"])
    by_id = {str(it["id"]): it for it in discovery_full}
    for rid in selected:
        r = library.by_id(rid)
        support_ids = list(dict.fromkeys(r.support_task_ids)) if r else []
        pool = [by_id[i] for i in support_ids if i in by_id]
        if len(pool) < channel_budgets[rid]:








            used = {str(it["id"]) for it in pool}
            from .gate import _dominant_type_of
            fam = _norm_family(_dominant_type_of(library, rid, cfg)) if r else ""
            if fam:
                for it in discovery_full:
                    if str(it["id"]) in used:
                        continue
                    if _norm_family(_task_type_of(it)) != fam:
                        continue
                    pool.append(it)
                    used.add(str(it["id"]))
                    if len(pool) >= channel_budgets[rid]:
                        break
        if len(pool) < channel_budgets[rid]:

            used = {str(it["id"]) for it in pool}
            for it in discovery_full:
                if str(it["id"]) in used:
                    continue
                pool.append(it)
                used.add(str(it["id"]))
                if len(pool) >= channel_budgets[rid]:
                    break
        channel_samples[rid] = pool[:channel_budgets[rid]]


    used_ids = {str(it["id"]) for items in channel_samples.values() for it in items}
    cand = [it for it in discovery_full if str(it["id"]) not in used_ids]

    scored = []
    for it in cand:
        g = _desc_of(it)
        sc = claim_score(g, library) if library.active else 0.0
        scored.append((sc, it))
    scored.sort(key=lambda x: x[0])
    discovery_items = [it for _, it in scored[:B0]]

    all_discovery_items = []
    seen = set()
    for items in channel_samples.values():
        for it in items:
            if str(it["id"]) not in seen:
                seen.add(str(it["id"]))
                all_discovery_items.append(it)
    for it in discovery_items:
        if str(it["id"]) not in seen:
            seen.add(str(it["id"]))
            all_discovery_items.append(it)

    return {
        "selected_channels": selected,
        "channel_budgets": channel_budgets,
        "channel_samples": channel_samples,
        "discovery_items": discovery_items,
        "all_discovery_items": all_discovery_items,
        "roles": roles,
    }
