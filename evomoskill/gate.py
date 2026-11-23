"""EvoMoSkill gate — source-isolated verification + whole-library acceptance (§5.5).

The frozen student's rollout is the judge (not an LLM). Two stages:

1. LOCAL gate (per candidate channel): build a library where ONLY that channel
   is replaced, run the student on v GATE tasks that did NOT participate in
   writing that candidate, compute the paired Δ = R(L') − R(L^(e)), and the
   conservative lower bound V_LCB = Δ̄ − z_{1−α}·SE − β·ΔC. A channel is
   eligible only if V_LCB > 0.

2. WHOLE-LIBRARY gate: assemble the full candidate package, run on v_g ANCHOR
   tasks, and check: full routed success, Shared negative-transfer, new-expert
   routability, token cost, regression anchor, active-expert-count cost.
   ΔUtility = ΔReward − β·ΔToken − κ·ΔK must be > 0 to commit (atomically).

Old-library (L^(e)) results on gate/anchor tasks are cached per epoch so the
paired comparison reuses one frozen-snapshot baseline.
"""
from __future__ import annotations

import json
import math
import os

from skillopt.utils import compute_score

from .library import SkillLibrary
from .rollout import build_env_for_items, close_env, rollout_on_env, student_rollout
from .router import Router
from .sampler import _task_type_of, family_subset, stratified_subsample

GATE_METRIC = "hard"


def _result_map(results: list[dict]) -> dict[str, dict]:
    return {str(r["id"]): r for r in results}


def _paired_deltas(old: list[dict], new: list[dict], metric: str = GATE_METRIC) -> list[float]:
    om = _result_map(old)
    deltas = []
    for r in new:
        o = om.get(str(r["id"]))
        if o is None:
            continue
        deltas.append(float(r.get(metric, 0)) - float(o.get(metric, 0)))
    return deltas


def _lcb(deltas: list[float], z: float, cost_delta: float, beta: float) -> float:
    if not deltas:
        return 0.0
    n = len(deltas)
    mean = sum(deltas) / n
    if n < 2:
        se = 0.0
    else:
        var = sum((d - mean) ** 2 for d in deltas) / (n - 1)
        se = math.sqrt(var / n)
    return mean - z * se - beta * cost_delta


def _cost_delta(old_lib: SkillLibrary, new_lib: SkillLibrary, cfg,
                delta_K: int = 0) -> float:
    """ΔC ≈ Δ|shared| + Δavg|routed| + κ·ΔK  (token units for first two)."""
    d_shared = new_lib.shared_tokens() - old_lib.shared_tokens()
    d_routed = new_lib.avg_routed_tokens() - old_lib.avg_routed_tokens()
    return d_shared + d_routed + cfg.kappa_expert * 1e4 * delta_K


def _rollout_with_lib(items, library, cfg, router, out_dir, workers=None,
                      env=None):
    """Run the student on `items` with `library`. If `env` (a pre-built env for
    these items' gamefiles) is given, REUSE it (reset+rerun) — env-init is the
    dominant cost, so the gate builds ONE val24 env and reuses it for every
    rollout in an epoch."""
    if env is not None:
        return rollout_on_env(env, items, library=library, router=router,
                              cfg=cfg, out_dir=out_dir)
    return student_rollout(items, library=library, router=router, cfg=cfg,
                           out_dir=out_dir, workers=workers)


class GateResult:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    @property
    def accept(self) -> bool:
        return bool(self.__dict__.get("accept"))

    def to_dict(self) -> dict:
        return self.__dict__


def evaluate_candidate(
    *,
    candidate_pkg: dict,
    library: SkillLibrary,
    cfg,
    router: Router,
    roles: dict,
    epoch_dir: str,
    writing_task_ids: set[str],
    old_gate_results: list[dict] | None = None,
    old_anchor_results: list[dict] | None = None,
    gate_env=None,
    stage1_ids: set[str] | None = None,
) -> GateResult:
    """Evaluate candidate."""
    z = cfg.z_score()
    os.makedirs(epoch_dir, exist_ok=True)




    candidate_pkg = {**candidate_pkg,
                     "routed": dict(candidate_pkg.get("routed", {}) or {})}
    skipped_unchanged: list[str] = []
    if candidate_pkg.get("shared") and \
            (candidate_pkg["shared"].get("content") or "").strip() \
            == (library.shared.content or "").strip():
        candidate_pkg["shared"] = None
        skipped_unchanged.append("shared")
    for rid in list(candidate_pkg["routed"].keys()):
        r = library.by_id(rid)
        c = candidate_pkg["routed"][rid]
        if r is not None \
                and (c.get("content") or "").strip() == (r.content or "").strip() \
                and (c.get("route_card") or r.route_card) == r.route_card:
            candidate_pkg["routed"].pop(rid)
            skipped_unchanged.append(f"routed:{rid}")
    if skipped_unchanged:
        print(f"    [gate] no-change channels dropped before gating: "
              f"{skipped_unchanged}", flush=True)







    if getattr(cfg, "p34_gate", False):
        return _evaluate_fused_p34(
            candidate_pkg=candidate_pkg, library=library, cfg=cfg, router=router,
            roles=roles, epoch_dir=epoch_dir, stage1_ids=stage1_ids,
            skipped_unchanged=skipped_unchanged)
    if getattr(cfg, "gate_fused", False):
        return _evaluate_fused(
            candidate_pkg=candidate_pkg, library=library, cfg=cfg, router=router,
            roles=roles, epoch_dir=epoch_dir, stage1_ids=stage1_ids,
            skipped_unchanged=skipped_unchanged)


    gate_pool = roles["gate"]
    anchor_pool = roles["anchor"]
    env_owned = False
    if gate_env is None and gate_pool:
        try:
            gate_env = build_env_for_items(gate_pool, len(gate_pool), cfg.seed)
            env_owned = True
        except Exception:  # noqa: BLE001 — fall back to per-rollout build
            gate_env = None

    def _run(items, lib, out_sub):
        d = os.path.join(epoch_dir, out_sub)
        os.makedirs(d, exist_ok=True)
        return _rollout_with_lib(items, lib, cfg, router, d, env=gate_env)

    def _cache_or_run(name, items, out_sub):







        if getattr(cfg, "gate_baseline_cache", False):
            fp = _library_fingerprint(library, [str(it["id"]) for it in items])
            d = os.path.join(library.out_root, "gate_cache", fp, out_sub)
        else:
            fp = ""
            d = os.path.join(epoch_dir, out_sub)
        os.makedirs(d, exist_ok=True)
        cache = os.path.join(d, "results.jsonl")
        if os.path.exists(cache):
            res = []
            with open(cache) as f:
                for line in f:
                    try:
                        res.append(json.loads(line))
                    except Exception:
                        pass
            if res and len(res) >= len(items):
                if fp:
                    print(f"    [gate] baseline cache HIT ({out_sub}, fp={fp}) "
                          f"— 0 rollouts", flush=True)
                return res
        res = _run(items, library, out_sub)
        with open(cache, "w") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return res

    try:
        old_gate = (old_gate_results if old_gate_results is not None
                    else _cache_or_run("old_gate", gate_pool, "old_gate"))
        old_anchor = (old_anchor_results if old_anchor_results is not None
                      else _cache_or_run("old_anchor", anchor_pool, "old_anchor"))


        routed_overrides: dict[str, dict] = {}
        for rid, c in candidate_pkg.get("routed", {}).items():
            routed_overrides[rid] = {"content": c["content"], "route_card": c["route_card"],
                                     "signature_keywords": c["signature_keywords"]}
        shared_override = None
        if candidate_pkg.get("shared"):
            shared_override = candidate_pkg["shared"]["content"]
        add_routed = []
        new_list = candidate_pkg.get("new") or []
        if isinstance(new_list, dict):
            new_list = [new_list]
        for nc in new_list:
            nid = library.next_id()
            nc = dict(nc)
            nc["id"] = nid
            add_routed.append({"id": nid, "content": nc["content"],
                               "route_card": nc["route_card"],
                               "signature_keywords": nc["signature_keywords"],
                               "family": str(nc.get("family") or ""),
                               "support_task_ids": [l.get("source_task_id") for l in nc.get("source_lessons", []) if l.get("source_task_id")]})








        local_reports: list[dict] = []
        def _local(channel, lib_c, out_sub, delta_K=0):
            sel = gate_pool
            sub_env = None
            if (channel.startswith("routed:")
                    and getattr(cfg, "gate_local_family_subset", False)):
                rid = channel.split(":", 1)[1]
                tt = _dominant_type_of(library, rid, cfg)
                if tt:
                    sel = family_subset(gate_pool, tt,
                                        getattr(cfg, "gate_local_family_n", 8),
                                        getattr(cfg, "gate_local_extra_n", 8),
                                        seed=cfg.seed)




                    try:
                        sub_env = build_env_for_items(sel, len(sel), cfg.seed)
                    except Exception:  # noqa: BLE001 — fall back to the shared env
                        sub_env = None
            try:
                if sub_env is not None:
                    d = os.path.join(epoch_dir, out_sub)
                    os.makedirs(d, exist_ok=True)
                    res = rollout_on_env(sub_env, sel, library=lib_c, router=router,
                                         cfg=cfg, out_dir=d)
                else:
                    res = _run(sel, lib_c, out_sub)
            finally:
                if sub_env is not None:
                    close_env(sub_env)
            old_sel = [_match(old_gate, i) for i in sel]
            deltas = _paired_deltas(old_sel, res, metric=GATE_METRIC)
            cd = _cost_delta(library, lib_c, cfg, delta_K)
            lcb = _lcb(deltas, z, cd, cfg.beta_token)
            local_reports.append({"channel": channel, "n": len(sel),
                                  "delta_mean": round(_mean(deltas), 4),
                                  "lcb": round(lcb, 4), "cost_delta": round(cd, 2),
                                  "eligible": lcb > 0})

        if shared_override is not None:
            _local("shared", library.eval_clone(shared_override=shared_override), "local_shared")
        for rid, ov in routed_overrides.items():
            _local(f"routed:{rid}", library.eval_clone(routed_overrides={rid: ov}),
                   f"local_{rid}")


        new_routability = None
        if add_routed:
            lib_c = library.eval_clone(add_routed=add_routed)
            _local(f"new:{len(add_routed)}experts", lib_c, "local_new",
                   delta_K=len(add_routed))

            per_expert: list[float] = []
            for nc in add_routed:
                sup_items = [it for it in anchor_pool + gate_pool
                             if str(it["id"]) in set(nc.get("support_task_ids", []))]
                if not sup_items:
                    continue
                hits = sum(1 for it in sup_items[:8]
                           if router.route_top1(_goal_of(it), lib_c, cfg) == nc["id"])
                per_expert.append(hits / max(1, len(sup_items[:8])))
            new_routability = (sum(per_expert) / len(per_expert)) if per_expert else None

        all_eligible = all(r["eligible"] for r in local_reports) if local_reports else False







        hard_tol = 1.0 / max(1, len(anchor_pool)) + 1e-9

        def _eval_whole(sh_ov, ro_ov, add_rt, out_sub):
            """Run the whole-anchor gate on a candidate subset; return (accept, report)."""
            new_lib = library.eval_clone(shared_override=sh_ov,
                                         routed_overrides=ro_ov,
                                         add_routed=add_rt)
            res = _run(anchor_pool, new_lib, out_sub)
            deltas = _paired_deltas(old_anchor, res, metric=GATE_METRIC)
            delta_K = len(add_rt)
            cd = _cost_delta(library, new_lib, cfg, delta_K=delta_K)
            lcb = _lcb(deltas, z, cd, cfg.beta_token)
            anchor_old_hard, _ = compute_score(old_anchor)
            anchor_new_hard, _ = compute_score(res)
            neg_xfer = _negative_transfer(old_anchor, res)
            hard_ok = anchor_new_hard >= anchor_old_hard - hard_tol
            routable_ok = (new_routability is None) or (new_routability > 0.0)
            net_positive = _mean(deltas) > 0





            per_type_ok, per_type = True, {}
            if getattr(cfg, "gate_per_type", False) and ro_ov:
                per_type_ok, per_type = _per_type_check(
                    anchor_pool, old_anchor, res,
                    getattr(cfg, "per_type_tol_tasks", 1))
            acc = bool(net_positive and hard_ok and routable_ok and per_type_ok
                       and neg_xfer <= cfg.neg_xfer_cap)
            rep = {
                "n": len(anchor_pool),
                "delta_mean": round(_mean(deltas), 4),
                "lcb": round(lcb, 4), "cost_delta": round(cd, 2),
                "anchor_old_hard": round(anchor_old_hard, 4),
                "anchor_new_hard": round(anchor_new_hard, 4),
                "hard_ok": hard_ok, "routable_ok": routable_ok,
                "net_positive": net_positive,
                "per_type_ok": per_type_ok,
                "neg_xfer": neg_xfer, "neg_xfer_cap": cfg.neg_xfer_cap,
                "locals_all_eligible": all_eligible,
                "delta_K": delta_K, "new_routability": new_routability,
            }
            if per_type:
                rep["per_type"] = per_type
            return acc, rep

        accept = False
        whole = None
        committed_pkg = None
        committed_new_ids: set[str] = set()
        dropped_channels: list[str] = []

        def _teach_new_for(kept_add: list[dict]) -> list[dict]:
            """Map kept gate-new (add_routed-style, with ids) back to the
            teach-result new candidates (with source_lessons) by content —
            _commit expects teach-result shape."""
            kept_contents = {(a.get("content") or "").strip() for a in kept_add}
            return [nc for nc in candidate_pkg.get("new", [])
                    if (nc.get("content") or "").strip() in kept_contents]

        if shared_override is not None or routed_overrides or add_routed:

            accept, whole = _eval_whole(shared_override, routed_overrides,
                                        add_routed, "whole_anchor")
            committed_pkg = {
                "shared": candidate_pkg.get("shared") if shared_override is not None else None,
                "routed": {rid: candidate_pkg["routed"][rid] for rid in routed_overrides}
                          if routed_overrides else {},
                "new": _teach_new_for(add_routed),
            }
            committed_new_ids = {nc["id"] for nc in add_routed}






            if not accept:
                local_by_chan = {r["channel"]: r.get("delta_mean", 0.0)
                                 for r in local_reports}
                droppable = []
                if shared_override is not None:
                    droppable.append(("shared", local_by_chan.get("shared", 0.0)))
                for rid in routed_overrides:
                    droppable.append((f"routed:{rid}",
                                      local_by_chan.get(f"routed:{rid}", 0.0)))
                if add_routed:
                    droppable.append((f"new:{len(add_routed)}experts",
                                      local_by_chan.get(f"new:{len(add_routed)}experts", 0.0)))
                droppable.sort(key=lambda x: x[1])
                for drop_chan, _d in droppable[:2]:
                    sh2 = shared_override if drop_chan != "shared" else None
                    ro2 = {k: v for k, v in routed_overrides.items()
                           if drop_chan != f"routed:{k}"}
                    add2 = [] if drop_chan.startswith("new:") else list(add_routed)
                    acc2, rep2 = _eval_whole(sh2, ro2, add2, f"whole_drop_{drop_chan}")
                    if acc2:
                        accept, whole = True, rep2
                        dropped_channels.append(drop_chan)
                        committed_pkg = {
                            "shared": (candidate_pkg.get("shared")
                                       if sh2 is not None else None),
                            "routed": ({rid: candidate_pkg["routed"][rid]
                                        for rid in ro2} if ro2 else {}),
                            "new": _teach_new_for(add2),
                        }
                        committed_new_ids = {nc["id"] for nc in add2}
                        whole["partial_commit"] = True
                        whole["dropped_channels"] = dropped_channels
                        break
                    else:
                        whole = {**whole, "partial_attempted_drop": drop_chan,
                                 "partial_drop_rep": rep2}

        kept_new = [nc for nc in add_routed if nc["id"] in committed_new_ids] if accept else []
        return GateResult(
            accept=accept, local=local_reports, whole=whole,
            new_candidate_ids=[nc["id"] for nc in add_routed],
            new_candidates=kept_new,
            committed_pkg=committed_pkg if accept else None,
            dropped_channels=dropped_channels,
            skipped_unchanged=skipped_unchanged,
        )
    finally:
        if env_owned and gate_env is not None:
            close_env(gate_env)

























def _evaluate_fused(*, candidate_pkg, library, cfg, router, roles, epoch_dir,
                    stage1_ids, skipped_unchanged) -> GateResult:
    from .baseline_store import BaselineStore

    pool = list(roles.get("anchor") or roles.get("gate") or [])
    empty = GateResult(accept=False, local=[], whole=None, new_candidate_ids=[],
                       new_candidates=[], committed_pkg=None, dropped_channels=[],
                       skipped_unchanged=skipped_unchanged, committed_runs=[])
    if not pool:
        return empty
    if roles.get("gate") and \
            {str(i["id"]) for i in roles["gate"]} != {str(i["id"]) for i in pool}:
        print("    [gate:fused] WARNING gate != anchor pool — using anchor pool",
              flush=True)
    try:
        epoch = int(os.path.basename(epoch_dir.rstrip("/")).lstrip("e") or 0)
    except ValueError:
        epoch = 0








    _pool_gamefiles: list[str] = []
    for _it in pool:
        _gf = str(_it.get("gamefile") or "")
        if _gf and _gf not in _pool_gamefiles:
            _pool_gamefiles.append(_gf)
    pool_env = None
    if len(_pool_gamefiles) == len(pool):
        try:
            pool_env = build_env_for_items(pool, len(pool), cfg.seed)
            print(f"    [gate:fused] P29 epoch env: 1 build for {len(pool)} games",
                  flush=True)
        except Exception:  # noqa: BLE001 — fall back to per-stage exact envs
            pool_env = None
    if pool_env is None:
        print("    [gate:fused] P29 epoch env unavailable — per-stage builds",
              flush=True)


    routed_overrides: dict[str, dict] = {}
    for rid, c in candidate_pkg.get("routed", {}).items():
        routed_overrides[rid] = {"content": c["content"], "route_card": c["route_card"],
                                 "signature_keywords": c["signature_keywords"]}
    shared_override = None
    if candidate_pkg.get("shared"):
        shared_override = candidate_pkg["shared"]["content"]
    add_routed: list[dict] = []
    new_list = candidate_pkg.get("new") or []
    if isinstance(new_list, dict):
        new_list = [new_list]
    for nc in new_list:
        nid = library.next_id()
        nc = dict(nc)
        nc["id"] = nid
        add_routed.append({"id": nid, "content": nc["content"],
                           "route_card": nc["route_card"],
                           "signature_keywords": nc["signature_keywords"],
                           "family": str(nc.get("family") or ""),
                           "support_task_ids": [l.get("source_task_id") for l in nc.get("source_lessons", []) if l.get("source_task_id")]})

    if shared_override is None and not routed_overrides and not add_routed:
        return empty


    new_routability = None
    if add_routed:
        lib_c0 = library.eval_clone(add_routed=add_routed)
        per_expert: list[float] = []
        for nc in add_routed:
            sup_items = [it for it in pool
                         if str(it["id"]) in set(nc.get("support_task_ids", []))]
            if not sup_items:
                continue
            hits = sum(1 for it in sup_items[:8]
                       if router.route_top1(_goal_of(it), lib_c0, cfg) == nc["id"])
            per_expert.append(hits / max(1, len(sup_items[:8])))
        new_routability = (sum(per_expert) / len(per_expert)) if per_expert else None

    s1_items, s2_items = _stage_split(pool, stage1_ids)
    store = BaselineStore(library.out_root) \
        if getattr(cfg, "gate_baseline_memo", False) else None
    ledger = {"baseline_s1": 0, "cand_s1": 0, "baseline_s2": 0, "cand_s2": 0,
              "confirm_base": 0, "confirm_cand": 0}



    def _stage_pass(items, sh_ov, ro_ov, add_rt, out_sub, lb_key, lc_key):
        """Implementation of stage pass."""
        old: list[dict] = []
        missing = list(items)
        if store is not None:
            valid, missing = store.valid_for(library, items)
            old = list(valid.values())
        env = None
        try:
            if missing:
                if pool_env is not None:

                    d = os.path.join(epoch_dir, f"{out_sub}_base")
                    os.makedirs(d, exist_ok=True)
                    miss = rollout_on_env(
                        pool_env, missing, library=library, router=router,
                        cfg=cfg, out_dir=d,
                        subset_gamefiles=[str(it["gamefile"]) for it in missing])
                elif len(missing) == len(items):

                    env = build_env_for_items(items, len(items), cfg.seed)
                    d = os.path.join(epoch_dir, f"{out_sub}_base")
                    os.makedirs(d, exist_ok=True)
                    miss = rollout_on_env(env, items, library=library, router=router,
                                          cfg=cfg, out_dir=d)
                else:



                    miss = _run_fresh_env(missing, library, router, cfg,
                                          os.path.join(epoch_dir, f"{out_sub}_basefill"))
                ledger[lb_key] += len(miss)
                if store is not None:
                    store.record_run(library, miss, epoch, tasks=missing)
                old = old + list(miss)
            clone = library.eval_clone(shared_override=sh_ov,
                                       routed_overrides=ro_ov, add_routed=add_rt)
            d = os.path.join(epoch_dir, out_sub)
            os.makedirs(d, exist_ok=True)
            if pool_env is not None:
                new = rollout_on_env(
                    pool_env, items, library=clone, router=router,
                    cfg=cfg, out_dir=d,
                    subset_gamefiles=[str(it["gamefile"]) for it in items])
            else:
                if env is None:
                    env = build_env_for_items(items, len(items), cfg.seed)
                new = rollout_on_env(env, items, library=clone, router=router,
                                     cfg=cfg, out_dir=d)
            ledger[lc_key] += len(new)
        finally:
            if env is not None:
                close_env(env)
        return old, new, clone

    def _stage1_verdict(items, old, new, *, cd, routable_ok):
        return _stage1_verdict_rule(items, old, new, cfg=cfg, cd=cd,
                                    routable_ok=routable_ok)

    def _final_verdict(items, old, new, *, cd, delta_K, routable_ok, ro_present,
                       bloat=None):
        return _final_verdict_rule(items, old, new, cfg=cfg, cd=cd, delta_K=delta_K,
                                   routable_ok=routable_ok, ro_present=ro_present,
                                   new_routability=new_routability, bloat=bloat)

    def _sequential_gate(sh_ov, ro_ov, add_rt, out_tag, keys):
        """Implementation of sequential gate."""
        lb1, lc1, lb2, lc2 = keys
        delta_K = len(add_rt)
        rout_ok = (new_routability is None) or (new_routability > 0.0)
        bloat = _bloat_for_subset(library, sh_ov, ro_ov, add_rt, cfg)
        old1, new1, clone1 = _stage_pass(s1_items, sh_ov, ro_ov, add_rt,
                                         f"{out_tag}_s1", lb1, lc1)
        cd = _cost_delta(library, clone1, cfg, delta_K=delta_K)
        v1, rep1 = _stage1_verdict(s1_items, old1, new1, cd=cd, routable_ok=rout_ok)
        if v1 == "commit":
            _acc, rep = _final_verdict(s1_items, old1, new1, cd=cd, delta_K=delta_K,
                                       routable_ok=rout_ok, ro_present=bool(ro_ov),
                                       bloat=bloat)
            rep.update({"stage": 1, "early": "commit", "stage1": rep1})
            return True, rep, [(clone1, new1)], old1, new1
        if v1 == "reject":
            rep = {"stage": 1, "early": "reject", "stage1": rep1,
                   "delta_mean": rep1["delta_mean"], "neg_xfer": rep1["neg_xfer"],
                   "new_routability": new_routability}
            return False, rep, [], old1, new1
        old2, new2, clone2 = _stage_pass(s2_items, sh_ov, ro_ov, add_rt,
                                         f"{out_tag}_s2", lb2, lc2)
        old_all = list(old1) + list(old2)
        new_all = list(new1) + list(new2)
        acc, rep = _final_verdict(s1_items + s2_items, old_all, new_all, cd=cd,
                                  delta_K=delta_K, routable_ok=rout_ok,
                                  ro_present=bool(ro_ov), bloat=bloat)
        rep.update({"stage": 2, "stage1": rep1})
        runs = [(clone1, new1), (clone2, new2)] if acc else []
        return acc, rep, runs, old_all, new_all

    def _attribute(old, new):
        return _attribute_rule(old, new, routed_overrides=routed_overrides,
                               shared_override=shared_override, add_routed=add_routed)

    def _teach_new_for(kept_add: list[dict]) -> list[dict]:
        kept_contents = {(a.get("content") or "").strip() for a in kept_add}
        return [nc for nc in candidate_pkg.get("new", [])
                if (nc.get("content") or "").strip() in kept_contents]


    accept, whole, committed_runs, old_all, new_all = _sequential_gate(
        shared_override, routed_overrides, add_routed, "fused",
        ("baseline_s1", "cand_s1", "baseline_s2", "cand_s2"))
    committed_pkg = None
    committed_new_ids: set[str] = set()
    dropped_channels: list[str] = []
    if accept:
        committed_pkg = {
            "shared": candidate_pkg.get("shared") if shared_override is not None else None,
            "routed": {rid: candidate_pkg["routed"][rid] for rid in routed_overrides}
                      if routed_overrides else {},
            "new": _teach_new_for(add_routed),
        }
        committed_new_ids = {nc["id"] for nc in add_routed}
    else:

        attr, attr_meta = _attribute(old_all, new_all)
        whole["attribution"] = attr
        whole["attribution_meta"] = attr_meta
        droppable: list[tuple[str, float]] = []
        if shared_override is not None:
            droppable.append(("shared", attr.get("shared", 0.0)))
        for rid in routed_overrides:
            droppable.append((f"routed:{rid}", attr.get(f"routed:{rid}", 0.0)))
        if add_routed:
            droppable.append((f"new:{len(add_routed)}experts",
                              attr.get(f"new:{len(add_routed)}experts", 0.0)))


        if whole.get("routable_ok") is False and add_routed:
            droppable = [(c, (-1e9 if c.startswith("new:") else d))
                         for c, d in droppable]
        droppable.sort(key=lambda x: x[1])






        worst_attr = droppable[0][1] if droppable else 0.0
        force_drop = bool(whole.get("routable_ok") is False and add_routed)
        if (droppable and getattr(cfg, "gate_partial_max_confirm", 1) > 0
                and (force_drop or worst_attr < 0)):
            drop_chan = droppable[0][0]
            sh2 = shared_override if drop_chan != "shared" else None
            ro2 = {k: v for k, v in routed_overrides.items()
                   if drop_chan != f"routed:{k}"}
            add2 = [] if drop_chan.startswith("new:") else list(add_routed)
            if sh2 is not None or ro2 or add2:
                acc2, rep2, runs2, _o2, _n2 = _sequential_gate(
                    sh2, ro2, add2, "confirm",
                    ("confirm_base", "confirm_cand", "confirm_base", "confirm_cand"))
                if acc2:
                    accept, whole = True, rep2
                    dropped_channels.append(drop_chan)
                    committed_runs = runs2
                    committed_pkg = {
                        "shared": (candidate_pkg.get("shared")
                                   if sh2 is not None else None),
                        "routed": ({rid: candidate_pkg["routed"][rid]
                                    for rid in ro2} if ro2 else {}),
                        "new": _teach_new_for(add2),
                    }
                    committed_new_ids = {nc["id"] for nc in add2}
                    whole["partial_commit"] = True
                    whole["dropped_channels"] = dropped_channels
                    whole["attribution"] = attr
                    whole["attribution_meta"] = attr_meta
                else:
                    whole = {**whole, "partial_attempted_drop": drop_chan,
                             "partial_drop_rep": rep2}
        else:

            whole["confirm_skipped"] = True
            whole["worst_attr"] = round(worst_attr, 4)

    whole = {**(whole or {}), "ledger": dict(ledger), "fused": True,
             "stage1_n": len(s1_items), "stage2_n": len(s2_items),
             "baseline_store": (store.stats() if store is not None else None)}
    if pool_env is not None:
        close_env(pool_env)
    kept_new = [nc for nc in add_routed if nc["id"] in committed_new_ids] if accept else []
    tot_b = ledger["baseline_s1"] + ledger["baseline_s2"] + ledger["confirm_base"]
    tot_c = ledger["cand_s1"] + ledger["cand_s2"] + ledger["confirm_cand"]
    print(f"    [gate:fused] rollouts: baseline={tot_b} candidate={tot_c} "
          f"TOTAL={tot_b + tot_c} (s1={ledger['baseline_s1'] + ledger['cand_s1']}, "
          f"s2={ledger['baseline_s2'] + ledger['cand_s2']}, "
          f"confirm={ledger['confirm_base'] + ledger['confirm_cand']}) "
          f"decision={'ACCEPT' if accept else 'REJECT'}"
          f"{(' partial:' + ','.join(dropped_channels)) if dropped_channels else ''}",
          flush=True)
    return GateResult(
        accept=accept, local=[], whole=whole,
        new_candidate_ids=[nc["id"] for nc in add_routed],
        new_candidates=kept_new,
        committed_pkg=committed_pkg if accept else None,
        dropped_channels=dropped_channels,
        skipped_unchanged=skipped_unchanged,
        committed_runs=(committed_runs if accept else []),
    )
























def _gate_score_key() -> str:
    """Gate score key."""
    from .bench import get_bench
    return "soft" if get_bench() == "scienceworld" else "hard"


def _trial_scores(results: list[dict]) -> dict[str, float]:
    key = _gate_score_key()
    return {str(r["id"]): float(r.get(key, 0)) for r in results}


def _trial_hard(results: list[dict]) -> dict[str, float]:
    return {str(r["id"]): float(r.get("hard", 0)) for r in results}


def _p34_task_table(old_trials: list[list[dict]], new_trials: list[list[dict]],
                    items: list[dict]) -> dict[str, dict]:
    """Implementation of p34 task table."""
    from .sampler import _norm_family
    type_of = {str(it["id"]): _norm_family(_task_type_of(it)) for it in items}
    k = len(new_trials)
    new_by_trial = [_trial_scores(t) for t in new_trials]
    old_by_trial = [_trial_scores(t) for t in old_trials]



    new_hard = [_trial_hard(t) for t in new_trials]
    old_hard = [_trial_hard(t) for t in old_trials]
    ids = sorted(set().union(*[set(m.keys()) for m in new_by_trial])) if k else []
    table: dict[str, dict] = {}
    for tid in ids:
        os_ = [m.get(tid) for m in old_by_trial]
        ns_ = [m.get(tid) for m in new_by_trial]
        if any(v is None for v in os_ + ns_):
            continue
        oh_ = [m.get(tid, 0.0) for m in old_hard]
        nh_ = [m.get(tid, 0.0) for m in new_hard]
        old_avg = sum(os_) / k
        new_avg = sum(ns_) / k
        table[tid] = {
            "old_avg": old_avg, "new_avg": new_avg,
            "delta": new_avg - old_avg,
            "stable_fix": all(v == 0 for v in oh_) and all(v == 1 for v in nh_),
            "stable_reg": all(v == 1 for v in oh_) and all(v == 0 for v in nh_),
            "task_type": type_of.get(tid, "_unknown_"),
        }
    return table


def _qa_flips(old_avg: float, new_avg: float) -> int:
    """Implementation of qa flips."""
    if old_avg < 0.5 and new_avg >= 0.5:
        return 1
    if old_avg >= 0.5 and new_avg < 0.5:
        return -1
    return 0


def _qa_flip_fuse(cured: int, harmed: int, pool_n: int, cfg,
                  *, min_net: int, max_harm: int) -> tuple[bool, str]:
    """Qa flip fuse."""
    if cured - harmed < min_net:
        return False, (f"net flips {cured - harmed} (cured {cured} − "
                       f"harmed {harmed}) below qa_flip_min_net={min_net}"
                       f" — no reliable cured task")
    if not getattr(cfg, "qa_flip_ratio_fuse", False):
        if harmed > max_harm:
            return False, (f"paired-flip fuse (qa): {harmed} majority-harmed "
                           f"tasks > qa_flip_max_harm={max_harm} "
                           f"(cured={cured})")
        return True, ""
    import math
    cap = max(max_harm, int(math.floor(pool_n * float(
        getattr(cfg, "qa_flip_max_harm_ratio", 0.06) or 0.06))))
    if harmed > cap:
        return False, (f"paired-flip ratio fuse (qa): {harmed} "
                       f"majority-harmed tasks > cap {cap} "
                       f"(pool {pool_n} × ratio "
                       f"{float(getattr(cfg, 'qa_flip_max_harm_ratio', 0.06)):g};"
                       f" cured={cured})")
    ratio = float(getattr(cfg, "qa_flip_cured_ratio", 2.0) or 2.0)
    if harmed > 0 and cured < ratio * harmed:
        return False, (f"paired-flip ratio fuse (qa): cured {cured} < "
                       f"{ratio:g}× harmed {harmed} — collateral not "
                       f"justified by the cure rate")
    return True, ""


def _p34_family_metrics(table: dict[str, dict]) -> dict[str, dict]:
    """Implementation of p34 family metrics."""
    out: dict[str, dict] = {}
    for tid, d in table.items():
        f = out.setdefault(d["task_type"], {"net": 0.0, "stable_fix": 0,
                                            "stable_reg": 0, "loss": 0.0,
                                            "n": 0, "old": 0.0, "new": 0.0,
                                            "cured": 0, "harmed": 0})
        f["net"] += d["delta"]
        f["loss"] += max(0.0, -d["delta"])
        f["stable_fix"] += int(d["stable_fix"])
        f["stable_reg"] += int(d["stable_reg"])
        f["n"] += 1
        f["old"] += d["old_avg"]
        f["new"] += d["new_avg"]
        flip = _qa_flips(float(d["old_avg"]), float(d["new_avg"]))
        if flip > 0:
            f["cured"] += 1
        elif flip < 0:
            f["harmed"] += 1
    for f in out.values():
        f["net"] = round(f["net"], 4)
        f["loss"] = round(f["loss"], 4)
        f["old"] = round(f["old"], 4)
        f["new"] = round(f["new"], 4)
    return out


def _p34_family_verdict(fm: dict | None, s_hat: float, tau_family: float,
                        rho_family: float, min_stable_fix: int,
                        repair: bool = False,
                        qa_sign: float | None = None,
                        qa_cfg=None) -> bool:
    """Implementation of p34 family verdict."""
    if fm is None or fm.get("n", 0) == 0:
        return False
    net_adj = fm["net"] - s_hat * fm["n"]
    if qa_cfg is not None and getattr(qa_cfg, "qa_paired_flip_gate", False):





        min_net = int(getattr(qa_cfg, "qa_flip_min_net", 1) or 0)
        max_harm = int(getattr(qa_cfg, "qa_flip_max_harm", 2) or 0)
        ok, _why = _qa_flip_fuse(int(fm.get("cured", 0)),
                                 int(fm.get("harmed", 0)),
                                 int(fm.get("n", 0) or 0), qa_cfg,
                                 min_net=min_net, max_harm=max_harm)
        return net_adj > 0 and ok
    if qa_cfg is not None and getattr(qa_cfg, "qa_margin_gate", False):
        max_reg = int(getattr(qa_cfg, "qa_gate_max_stable_reg", 1) or 0)
        sign_min = float(getattr(qa_cfg, "qa_gate_sign_min", 0.8) or 0.8)
        ok = (net_adj >= tau_family and fm["loss"] <= rho_family
              and int(fm.get("stable_reg", 0)) <= max_reg)
        if qa_sign is not None:
            ok = ok and qa_sign >= sign_min
        return ok
    if repair:
        return fm["stable_fix"] >= 1 and fm["loss"] <= rho_family
    return (net_adj >= tau_family and fm["loss"] <= rho_family
            and fm["stable_fix"] >= min_stable_fix)


def _qa_family_trial_sign(old_trials: list[list[dict]],
                          new_trials: list[list[dict]],
                          items: list[dict], fam: str) -> float | None:
    """Implementation of qa family trial sign."""
    from .sampler import _norm_family
    if not old_trials or not new_trials:
        return None
    fam_ids = {str(it.get("id")) for it in items
               if _norm_family(_task_type_of(it)) == fam}
    if not fam_ids:
        return None
    key = _gate_score_key()
    k = min(len(old_trials), len(new_trials))
    margins: list[float] = []
    for k_i in range(k):
        om = {str(r.get("id")): float(r.get(key, r.get("hard", 0)) or 0)
              for r in (old_trials[k_i] or [])}
        nm = {str(r.get("id")): float(r.get(key, r.get("hard", 0)) or 0)
              for r in (new_trials[k_i] or [])}
        pair = fam_ids & set(om) & set(nm)
        if not pair:
            continue
        margins.append(sum(nm[t] - om[t] for t in pair))
    if not margins:
        return None
    return sum(1 for m in margins if m > 0) / len(margins)


def _p34_global_verdict(net: float, loss: float, tau_global: float,
                        rho_global: float) -> bool:
    """Implementation of p34 global verdict."""
    return net >= tau_global and loss <= rho_global


def _evaluate_fused_p34(*, candidate_pkg, library, cfg, router, roles, epoch_dir,
                        stage1_ids, skipped_unchanged) -> GateResult:
    import copy as _copy

    from .baseline_store import BaselineStore
    cfg = _copy.copy(cfg)
    cfg.router_cache = False

    pool = list(roles.get("anchor") or roles.get("gate") or [])
    empty = GateResult(accept=False, local=[], whole=None, new_candidate_ids=[],
                       new_candidates=[], committed_pkg=None, dropped_channels=[],
                       skipped_unchanged=skipped_unchanged, committed_runs=[])
    if not pool:
        return empty
    try:
        epoch = int(os.path.basename(epoch_dir.rstrip("/")).lstrip("e") or 0)
    except ValueError:
        epoch = 0

    K = max(1, int(getattr(cfg, "gate_trials_k", 1) or 1))
    temp = getattr(cfg, "gate_temperature", None)
    tau_family = float(getattr(cfg, "tau_family", 2.0))
    rho_family = float(getattr(cfg, "rho_family", 1.0))
    tau_global = float(getattr(cfg, "tau_global", 3.0))
    rho_global = float(getattr(cfg, "rho_global", 2.0))
    min_stable_fix = int(getattr(cfg, "family_min_stable_fix", 2))


    _pool_gamefiles: list[str] = []
    for _it in pool:
        _gf = str(_it.get("gamefile") or "")
        if _gf and _gf not in _pool_gamefiles:
            _pool_gamefiles.append(_gf)
    pool_env = None
    if len(_pool_gamefiles) == len(pool):
        try:
            pool_env = build_env_for_items(pool, len(pool), cfg.seed)
            print(f"    [gate:p34] epoch env: 1 build for {len(pool)} games "
                  f"(K={K}, temp={temp})", flush=True)
        except Exception:  # noqa: BLE001
            pool_env = None


    routed_overrides: dict[str, dict] = {}
    for rid, c in candidate_pkg.get("routed", {}).items():
        routed_overrides[rid] = {"content": c["content"], "route_card": c["route_card"],
                                 "signature_keywords": c["signature_keywords"]}
    shared_override = None
    if candidate_pkg.get("shared"):
        shared_override = candidate_pkg["shared"]["content"]
    add_routed: list[dict] = []
    new_list = candidate_pkg.get("new") or []
    if isinstance(new_list, dict):
        new_list = [new_list]
    for nc in new_list:
        nid = library.next_id()
        nc = dict(nc)
        nc["id"] = nid
        add_routed.append({"id": nid, "content": nc["content"],
                           "route_card": nc["route_card"],
                           "signature_keywords": nc["signature_keywords"],



                           "family": str(nc.get("family") or ""),
                           "target_diagnoses": nc.get("target_diagnoses", []),
                           "support_task_ids": [l.get("source_task_id") for l in nc.get("source_lessons", []) if l.get("source_task_id")]})
    if shared_override is None and not routed_overrides and not add_routed:
        if pool_env is not None:
            close_env(pool_env)
        return empty



    card_lane_verdicts: dict[str, dict] = {}
    if getattr(cfg, "evomoskill_v4", False) \
            and getattr(cfg, "routing_card_lane", False):
        for rid in list(routed_overrides):
            ov = routed_overrides[rid]
            r = library.by_id(rid)
            if r is None:
                continue
            same_content = (ov.get("content", r.content) or "").strip() \
                == (r.content or "").strip()
            card_diff = (ov.get("route_card", r.route_card) != r.route_card
                         or list(ov.get("signature_keywords",
                                        r.signature_keywords))
                         != list(r.signature_keywords))
            if same_content and card_diff:
                routed_overrides.pop(rid)


        card_rids = [rid for rid in list(candidate_pkg.get("routed", {}) or {})
                     if rid not in routed_overrides
                     and (candidate_pkg["routed"][rid].get("content") or "").strip()
                     == ((library.by_id(rid).content if library.by_id(rid) else "") or "").strip()]
        for rid in card_rids:
            card_lane_verdicts[f"routed:{rid}"] = _routing_card_dry_run(
                library=library, cfg=cfg, router=router, pool=pool,
                rid=rid, ov=candidate_pkg["routed"][rid])
        if card_lane_verdicts:
            print(f"    [gate:v4] routing-card lane (zero rollouts): "
                  f"{ {c: v.get('accept') for c, v in card_lane_verdicts.items()} }",
                  flush=True)

    if shared_override is None and not routed_overrides and not add_routed:
        if pool_env is not None:
            close_env(pool_env)
        if card_lane_verdicts:
            accepted_cards = [c for c, v in card_lane_verdicts.items()
                              if v.get("accept")]
            acc_card_rids = {c.split(":", 1)[1] for c in accepted_cards}
            committed_pkg = ({
                "shared": None,
                "routed": {rid: candidate_pkg["routed"][rid]
                           for rid in acc_card_rids},
                "new": [],
            } if accepted_cards else None)
            whole = {"case_level": True, "p34": True, "v4": True,
                     "routing_card_lane": True,
                     "channel_verdicts": card_lane_verdicts,
                     "family_fr": {},
                     "ledger": {"baseline": 0, "candidate": 0}}
            return GateResult(
                accept=bool(accepted_cards), local=[], whole=whole,
                new_candidate_ids=[], new_candidates=[],
                committed_pkg=committed_pkg,
                dropped_channels=[c for c in card_lane_verdicts
                                  if c not in accepted_cards],
                skipped_unchanged=skipped_unchanged, committed_runs=[])
        return empty




    cold = library.K == 0 and not (library.shared.content or "").strip()
    if getattr(cfg, "evomoskill_v4", False) \
            and getattr(cfg, "cold_start_sequenced", False) and cold:
        if pool_env is not None:
            close_env(pool_env)
        gr = _evaluate_cold_start_v4(
            candidate_pkg=candidate_pkg, library=library, cfg=cfg,
            router=router, pool=pool, epoch_dir=epoch_dir,
            skipped_unchanged=skipped_unchanged,
            shared_override=shared_override, add_routed=add_routed)
        if card_lane_verdicts:
            (gr.whole or {}).setdefault("channel_verdicts", {}).update(
                card_lane_verdicts)
        return gr


    card_changed: set[str] = set()
    for rid, ov in routed_overrides.items():
        r = library.by_id(rid)
        if r is not None and ov.get("route_card", r.route_card) != r.route_card:
            card_changed.add(rid)


    new_routability = None





    v4_birth = bool(getattr(cfg, "evomoskill_v4", False)
                    and getattr(cfg, "birth_ab_gate", False))
    new_ab_verdicts: dict[str, dict] = {}
    all_new: list[dict] = list(add_routed)
    _ab_rollouts = {"baseline": 0, "candidate": 0}
    if add_routed and v4_birth:
        ab_store = BaselineStore(library.out_root) \
            if getattr(cfg, "gate_baseline_memo", False) else None
        for i, nc in enumerate(add_routed):
            new_ab_verdicts[f"new:{nc['id']}"] = _birth_ab_verdict(
                nc=nc, library=library, cfg=cfg, router=router, pool=pool,
                epoch_dir=epoch_dir, env=pool_env, ledger=_ab_rollouts,
                store=ab_store, epoch=epoch, base_shared=None,
                tag=f"birth{i:02d}")
        print(f"    [gate:v4] birth A/B lane: "
              f"{ {c: v.get('accept') for c, v in new_ab_verdicts.items()} } "
              f"(rollouts base={_ab_rollouts['baseline']} "
              f"cand={_ab_rollouts['candidate']})", flush=True)
        add_routed = []
    elif add_routed:
        lib_c0 = library.eval_clone(add_routed=add_routed)
        per_expert: list[float] = []
        for nc in add_routed:
            sup_items = [it for it in pool
                         if str(it["id"]) in set(nc.get("support_task_ids", []))]
            if not sup_items:
                continue
            hits = sum(1 for it in sup_items[:8]
                       if router.route_top1(_goal_of(it), lib_c0, cfg) == nc["id"])
            per_expert.append(hits / max(1, len(sup_items[:8])))
        new_routability = (sum(per_expert) / len(per_expert)) if per_expert else None

    s1_items, s2_items = _stage_split(pool, stage1_ids)
    n_pool, n_s1 = len(pool), len(s1_items)
    store = BaselineStore(library.out_root) \
        if getattr(cfg, "gate_baseline_memo", False) else None
    ledger = {"baseline": 0, "candidate": 0, "confirm_base": 0, "confirm_cand": 0}
    ledger["baseline"] += _ab_rollouts["baseline"]
    ledger["candidate"] += _ab_rollouts["candidate"]




    fam_section = ""
    if getattr(cfg, "evomoskill_v4", False) \
            and getattr(cfg, "family_section_lane", False) \
            and shared_override is not None:
        fam_section = str((candidate_pkg.get("shared") or {}).get(
            "family_section") or "")
    if fam_section and not routed_overrides and not add_routed:
        fs_v = _family_section_verdict(
            library=library, cfg=cfg, router=router, pool=pool,
            epoch_dir=epoch_dir, env=pool_env, store=store, epoch=epoch,
            shared_override=shared_override, fam=fam_section, ledger=ledger)
        probe_trials = fs_v.pop("probe_trials", None)
        fs_table = fs_v.pop("task_table", {})
        if pool_env is not None:
            close_env(pool_env)
        fs_acc = bool(fs_v.get("accept"))
        accepted_cards = [c for c, v in card_lane_verdicts.items()
                          if v.get("accept")]
        channel_verdicts = {**card_lane_verdicts, "shared": fs_v}
        committed_pkg = None
        committed_trials = None
        committed_runs: list = []
        if fs_acc or accepted_cards:
            committed_pkg = {
                "shared": candidate_pkg.get("shared") if fs_acc else None,
                "routed": {c.split(":", 1)[1]: candidate_pkg["routed"][c.split(":", 1)[1]]
                           for c in accepted_cards},
                "new": [],
            }
        if fs_acc and probe_trials is not None:
            clone = library.eval_clone(shared_override=shared_override)
            committed_trials = (clone, probe_trials["candidate"])
            committed_runs = [(clone, [list(t) for t in probe_trials["candidate"]])]
        whole = {"case_level": True, "p34": True, "v4": True, "fused": True,
                 "family_section": fam_section,
                 "channel_verdicts": channel_verdicts,
                 "family_fr": {}, "ledger": dict(ledger),
                 "task_table": fs_table,
                 "routable_ok": True, "new_routability": None}
        print(f"    [gate:v4] family-section lane ({fam_section}): "
              f"{'ACCEPT' if fs_acc else 'REJECT'} "
              f"net={fs_v.get('net_gain_adj')} sfix={fs_v.get('stable_fix')} "
              f"loss={fs_v.get('loss')} "
              f"ctrl_streg={fs_v.get('control_stable_reg')}", flush=True)
        return GateResult(
            accept=bool(fs_acc or accepted_cards), local=[], whole=whole,
            new_candidate_ids=[], new_candidates=[],
            committed_pkg=committed_pkg,
            dropped_channels=[c for c, v in channel_verdicts.items()
                              if not v.get("accept")],
            skipped_unchanged=skipped_unchanged,
            committed_runs=committed_runs,
            committed_trials=committed_trials,
            family_scores={})

    def _run_trials(items, lib, out_tag, use_store: bool):
        """K trials of one library over `items` (baseline side consults the
        per-task trial memo). Returns a list of K result lists."""
        trials: list[list[dict]] = []
        missing = list(items)
        if use_store and store is not None:
            valid, missing = store.valid_for_trials(library, items, K)
            trials = [[valid[str(it["id"])][k_i] for it in items
                       if str(it["id"]) in valid] for k_i in range(K)]
        if missing:
            fresh_trials: list[list[dict]] = []
            for k_i in range(K):
                d = os.path.join(epoch_dir, f"{out_tag}_base_k{k_i}")
                os.makedirs(d, exist_ok=True)
                if pool_env is not None:
                    res = rollout_on_env(
                        pool_env, missing, library=library, router=router,
                        cfg=cfg, out_dir=d, temperature=temp,
                        subset_gamefiles=[str(it["gamefile"]) for it in missing])
                else:
                    res = _run_fresh_env(missing, library, router, cfg, d)
                fresh_trials.append(res)
                ledger["baseline"] += len(res)
                if len(trials) <= k_i:
                    trials.append(res)
                else:
                    trials[k_i] = trials[k_i] + res
            if store is not None:
                store.record_trials(library, fresh_trials, epoch, tasks=missing)
        return trials

    def _stage_pass_k(items, sh_ov, ro_ov, add_rt, out_tag, lb_key, lc_key):
        """K-trial stage pass: baseline trials (memo-accelerated) + candidate
        trials. Returns (old_trials, new_trials, clone)."""
        old_trials = _run_trials(items, library, out_tag, use_store=True)
        clone = library.eval_clone(shared_override=sh_ov,
                                   routed_overrides=ro_ov, add_routed=add_rt)
        new_trials: list[list[dict]] = []
        for k_i in range(K):
            d = os.path.join(epoch_dir, f"{out_tag}_cand_k{k_i}")
            os.makedirs(d, exist_ok=True)
            if pool_env is not None:
                res = rollout_on_env(
                    pool_env, items, library=clone, router=router,
                    cfg=cfg, out_dir=d, temperature=temp,
                    subset_gamefiles=[str(it["gamefile"]) for it in items])
            else:
                res = _run_fresh_env(items, clone, router, cfg, d)
            ledger[lc_key] += len(res)
            new_trials.append(res)
        _save_trials(epoch_dir, out_tag, old_trials, new_trials)
        return old_trials, new_trials, clone

    def _save_trials(_ed, out_tag, old_trials, new_trials):
        try:
            with open(os.path.join(epoch_dir, f"{out_tag}_trials.json"), "w") as f:
                json.dump({"baseline": old_trials, "candidate": new_trials},
                          f, ensure_ascii=False, default=str)
        except Exception:  # noqa: BLE001 — diagnostics only
            pass

    def _teach_new_for(kept_add: list[dict]) -> list[dict]:
        kept_contents = {(a.get("content") or "").strip() for a in kept_add}
        return [nc for nc in candidate_pkg.get("new", [])
                if (nc.get("content") or "").strip() in kept_contents]



    if shared_override is None and not routed_overrides and not add_routed \
            and new_ab_verdicts:
        channel_verdicts = {**card_lane_verdicts, **new_ab_verdicts}
        accepted = [c for c, v in channel_verdicts.items() if v.get("accept")]
        add_acc = [nc for nc in all_new if f"new:{nc['id']}" in accepted]
        accept = bool(accepted)
        committed_pkg = None
        committed_runs: list = []
        committed_trials = None
        fam_c: dict = {}
        net_c = 0.0
        whole_task_table: dict = {}
        if accept:
            committed_pkg = {
                "shared": None,
                "routed": {c.split(":", 1)[1]: candidate_pkg["routed"][c.split(":", 1)[1]]
                           for c in accepted if c.startswith("routed:")
                           and c.split(":", 1)[1] in (candidate_pkg.get("routed") or {})},
                "new": _teach_new_for(add_acc),
            }
            if add_acc:
                oldc, newc, clonec = _stage_pass_k(
                    pool, None, {}, add_acc, "p34_confirm",
                    "confirm_base", "confirm_cand")
                committed_runs = [(clonec, [list(t) for t in newc])]
                committed_trials = (clonec, newc)
                tabc = _p34_task_table(oldc, newc, pool)
                fam_c = _p34_family_metrics(tabc)
                net_c = round(sum(d["delta"] for d in tabc.values()), 4)
                whole_task_table = tabc
        whole = {
            "case_level": True, "p34": True, "v4": True, "fused": True,
            "stage": 2, "birth_ab_lane": True,
            "channel_verdicts": channel_verdicts,
            "family_fr": {t: {"fix": d["stable_fix"], "regress": d["stable_reg"],
                              "old": d["old"], "new": d["new"]}
                          for t, d in fam_c.items()},
            "net_gain": net_c, "ledger": dict(ledger),
            "task_table": whole_task_table,
            "routable_ok": all(v.get("routable_ok", True)
                               for v in new_ab_verdicts.values()),
            "new_routability": None,
        }
        if pool_env is not None:
            close_env(pool_env)
        chan_str = "|".join(f"{c}:{'pass' if v.get('accept') else 'fail'}"
                            for c, v in channel_verdicts.items())
        print(f"    [gate:v4] birth-lane-only epoch channels={chan_str} "
              f"decision={'ACCEPT' if accept else 'REJECT'}", flush=True)
        return GateResult(
            accept=accept, local=[], whole=whole,
            new_candidate_ids=[nc["id"] for nc in all_new],
            new_candidates=(add_acc if accept else []),
            committed_pkg=committed_pkg,
            dropped_channels=[c for c in channel_verdicts
                              if c not in accepted],
            skipped_unchanged=skipped_unchanged,
            committed_runs=committed_runs,
            committed_trials=committed_trials,
            family_scores={t: {"old": d["old"], "new": d["new"], "n": d["n"]}
                           for t, d in fam_c.items()},
        )


    whole: dict = {}
    old1, new1, clone1 = _stage_pass_k(s1_items, shared_override, routed_overrides,
                                       add_routed, "p34_s1", "baseline", "candidate")
    tab1 = _p34_task_table(old1, new1, s1_items)
    fam1 = _p34_family_metrics(tab1)
    net_s1 = round(sum(d["delta"] for d in tab1.values()), 4)
    loss_s1 = round(sum(max(0.0, -d["delta"]) for d in tab1.values()), 4)
    streg_s1 = sum(d["stable_reg"] for d in tab1.values())
    tau_s1 = tau_global * (n_s1 / max(1, n_pool))
    rho_s1 = rho_global * (n_s1 / max(1, n_pool))
    s1_rep = {"n": n_s1, "net_gain": net_s1, "loss": loss_s1,
              "stable_reg": streg_s1, "tau_s1": round(tau_s1, 3),
              "rho_s1": round(rho_s1, 3), "family": fam1}







    n_channels_pkg = (1 if shared_override is not None else 0) \
        + len(routed_overrides) \
        + (len(all_new) if v4_birth else len(add_routed))
    if n_channels_pkg <= 1 and (
            net_s1 <= -tau_s1 or loss_s1 > rho_s1 + max(1.0, rho_s1)):
        whole = {"stage": 1, "early": "reject", "stage1": s1_rep,
                 "delta_mean": round(net_s1 / max(1, n_s1), 4),
                 "why": "stage-1 loss beyond calibrated noise"}
        whole.update({"ledger": dict(ledger), "fused": True, "p34": True})
        if pool_env is not None:
            close_env(pool_env)
        print(f"    [gate:p34] stage-1 REJECT (net={net_s1} ≤ −τ={-tau_s1:.1f} "
              f"or loss={loss_s1} > ρ)", flush=True)
        return GateResult(accept=False, local=[], whole=whole,
                          new_candidate_ids=[nc["id"] for nc in
                                             (all_new if v4_birth else add_routed)],
                          new_candidates=[], committed_pkg=None,
                          dropped_channels=[], skipped_unchanged=skipped_unchanged,
                          committed_runs=[])

    fam_ok_s1 = all(
        d["net"] >= -max(1.0, rho_family * 0.5) for d in fam1.values())
    stfix_s1 = sum(d["stable_fix"] for d in tab1.values())
    if (net_s1 >= tau_s1 and loss_s1 <= rho_s1 and stfix_s1 >= 1 and fam_ok_s1
            and (new_routability is None or new_routability > 0.0)):
        s1_rep["why"] = "stage-1 calibrated early accept"
        whole.update({"stage": 1, "early": "commit", "stage1": s1_rep,
                      "delta_mean": round(net_s1 / max(1, n_s1), 4)})


    else:
        s1_rep["why"] = "continue to full pool"


    old2, new2, clone2 = _stage_pass_k(s2_items, shared_override, routed_overrides,
                                       add_routed, "p34_s2", "baseline", "candidate")
    old_all = [old1[k] + old2[k] for k in range(K)]
    new_all = [new1[k] + new2[k] for k in range(K)]
    table = _p34_task_table(old_all, new_all, pool)
    fam = _p34_family_metrics(table)


    changed_rids = set(routed_overrides) | {a["id"] for a in add_routed}
    ctrl_deltas = [d["delta"] for tid, d in table.items()
                   if _routed_of(tid, new_all, old_all) not in changed_rids]
    s_hat = (sum(ctrl_deltas) / len(ctrl_deltas)) if ctrl_deltas else \
        (sum(d["delta"] for d in table.values()) / max(1, len(table)))
    n_ctrl = len(ctrl_deltas)
    net_global = round(sum(d["delta"] for d in table.values()), 4)
    loss_global = round(sum(max(0.0, -d["delta"]) for d in table.values()), 4)
    stfix_global = sum(d["stable_fix"] for d in table.values())
    streg_global = sum(d["stable_reg"] for d in table.values())



    cured_global = sum(1 for d in table.values()
                       if _qa_flips(float(d["old_avg"]), float(d["new_avg"])) > 0)
    harmed_global = sum(1 for d in table.values()
                        if _qa_flips(float(d["old_avg"]), float(d["new_avg"])) < 0)


    channel_verdicts: dict[str, dict] = {}

    if shared_override is not None:
        if changed_rids and ctrl_deltas:
            scale = n_pool / max(1, n_ctrl)
            net_shared = round(sum(ctrl_deltas) * scale, 4)
            loss_shared = round(sum(max(0.0, -x) for x in ctrl_deltas) * scale, 4)
            basis = f"control-group×{scale:.2f} (n_ctrl={n_ctrl})"






            loss_bound_shared = max(rho_global, scale)
        else:
            net_shared, loss_shared = net_global, loss_global
            loss_bound_shared = rho_global
            basis = "full pool"
        acc_sh = (_p34_global_verdict(net_shared, loss_shared, tau_global,
                                      loss_bound_shared)
                  and (new_routability is None or new_routability > 0.0))
        if getattr(cfg, "qa_paired_flip_gate", False):




            _min_net = int(getattr(cfg, "qa_flip_min_net", 1) or 0)
            _max_harm = int(getattr(cfg, "qa_flip_max_harm", 2) or 0)
            _fuse_ok, _fuse_why = _qa_flip_fuse(
                int(cured_global), int(harmed_global), int(n_pool), cfg,
                min_net=_min_net, max_harm=_max_harm)
            acc_sh = (net_shared > 0
                      and _fuse_ok
                      and (new_routability is None or new_routability > 0.0))
        channel_verdicts["shared"] = {
            "accept": bool(acc_sh), "net_gain": net_shared, "loss": loss_shared,
            "cured": int(cured_global), "harmed": int(harmed_global),
            "tau": tau_global, "rho": loss_bound_shared, "basis": basis}

    repair_flags = {rid: bool((candidate_pkg.get("routed", {}).get(rid) or {})
                              .get("repair"))
                    for rid in routed_overrides}
    for rid in routed_overrides:
        fam_tt = _dominant_type_of(library, rid, cfg)
        fm = fam.get(fam_tt)
        if fm is None or fm["n"] == 0:
            channel_verdicts[f"routed:{rid}"] = {
                "accept": False, "why": "no pool tasks in expert's family",
                "family": fam_tt}
            continue
        net_adj = round(fm["net"] - s_hat * fm["n"], 4)
        loss_adj = fm["loss"]


        _qa_sign = (_qa_family_trial_sign(old_all, new_all, pool, fam_tt)
                    if getattr(cfg, "qa_margin_gate", False) else None)
        acc_r = _p34_family_verdict(fm, s_hat, tau_family, rho_family,
                                    min_stable_fix,
                                    repair=bool(repair_flags.get(rid)),
                                    qa_sign=_qa_sign, qa_cfg=cfg)



        _xharm = None
        if getattr(cfg, "qa_family_scoped_gate", False):
            _xharm = int(harmed_global) - int(fm.get("harmed", 0))
            if acc_r and _xharm > 0:
                acc_r = False
        channel_verdicts[f"routed:{rid}"] = {
            "accept": bool(acc_r), "family": fam_tt, "net_gain_adj": net_adj,
            "loss": loss_adj, "stable_fix": fm["stable_fix"],
            "stable_reg": fm["stable_reg"], "tau": tau_family, "rho": rho_family,
            "cured": int(fm.get("cured", 0)), "harmed": int(fm.get("harmed", 0)),
            "repair": bool(repair_flags.get(rid)), "s_hat": round(s_hat, 4),
            **({"qa_sign": round(_qa_sign, 3)} if _qa_sign is not None else {}),
            **({"cross_family_harmed": _xharm,
                "why": f"cross-family harm {_xharm} > 0 (family-scoped gate)"}
               if _xharm else {})}

    for nc in add_routed:
        fam_tt = ""
        sup_ids = set(nc.get("support_task_ids", []))
        for tid, d in table.items():
            if tid in sup_ids:
                fam_tt = d["task_type"]
                break
        fm = fam.get(fam_tt) if fam_tt else None
        if fm is None or fm["n"] == 0:
            acc_n = (new_routability is not None and new_routability > 0.0
                     and net_global >= 0)
            channel_verdicts[f"new:{nc['id']}"] = {
                "accept": bool(acc_n), "why": "no pool tasks in support family; "
                "judged on routability + non-negative global delta",
                "family": fam_tt}
        else:
            net_adj = round(fm["net"] - s_hat * fm["n"], 4)
            _qa_sign_n = (_qa_family_trial_sign(old_all, new_all, pool, fam_tt)
                          if getattr(cfg, "qa_margin_gate", False) else None)
            acc_n = (_p34_family_verdict(fm, s_hat, tau_family, rho_family,
                                         min_stable_fix,
                                         qa_sign=_qa_sign_n, qa_cfg=cfg)
                     and (new_routability is None or new_routability > 0.0))

            _xharm_n = None
            if getattr(cfg, "qa_family_scoped_gate", False):
                _xharm_n = int(harmed_global) - int(fm.get("harmed", 0))
                if acc_n and _xharm_n > 0:
                    acc_n = False
            channel_verdicts[f"new:{nc['id']}"] = {
                "accept": bool(acc_n), "family": fam_tt, "net_gain_adj": net_adj,
                "loss": fm["loss"], "stable_fix": fm["stable_fix"],
                "tau": tau_family, "rho": rho_family,
                "cured": int(fm.get("cured", 0)),
                "harmed": int(fm.get("harmed", 0)),
                **({"qa_sign": round(_qa_sign_n, 3)}
                   if _qa_sign_n is not None else {}),
                **({"cross_family_harmed": _xharm_n,
                    "why": f"cross-family harm {_xharm_n} > 0 (family-scoped "
                           f"gate)"} if _xharm_n else {})}

    if new_ab_verdicts:
        channel_verdicts.update(new_ab_verdicts)


    global_ok = _p34_global_verdict(net_global, loss_global, tau_global, rho_global)
    if card_changed:
        for rid in list(card_changed):
            v = channel_verdicts.get(f"routed:{rid}")
            if v and v.get("accept") and not global_ok:
                v["accept"] = False
                v["why"] = "route-card change requires global verdict; global failed"

    accepted = [c for c, v in channel_verdicts.items() if v.get("accept")]
    rejected = {c: v for c, v in channel_verdicts.items() if not v.get("accept")}
    dropped_channels: list[str] = []


    sh_acc = "shared" in accepted

    card_rids_acc = {c.split(":", 1)[1] for c in accepted
                     if c.startswith("routed:")
                     and c.split(":", 1)[1] not in routed_overrides}
    ro_acc = {rid for rid in routed_overrides if f"routed:{rid}" in accepted} \
        | card_rids_acc
    new_src = all_new if v4_birth else add_routed
    add_acc = [nc for nc in new_src if f"new:{nc['id']}" in accepted]
    full_package = (shared_override is not None) == sh_acc and \
        (ro_acc - card_rids_acc) == set(routed_overrides) and \
        len(add_acc) == len(new_src)

    committed_pkg = None
    committed_new_ids: set[str] = set()
    committed_runs: list = []
    committed_trials = None
    confirm_table: dict = {}
    accept = False
    if sh_acc or ro_acc or add_acc:



        if full_package and not (v4_birth and add_acc):

            accept = True
            committed_pkg = {
                "shared": candidate_pkg.get("shared") if sh_acc else None,
                "routed": {rid: candidate_pkg["routed"][rid] for rid in ro_acc},
                "new": _teach_new_for(add_acc),
            }
            committed_new_ids = {nc["id"] for nc in add_acc}
            committed_runs = [(clone1, new1), (clone2, new2)]
            committed_trials = (clone2, [new1[k] + new2[k] for k in range(K)])
        elif getattr(cfg, "gate_partial_max_confirm", 1) > 0:


            sh2 = shared_override if sh_acc else None
            ro2 = {rid: routed_overrides[rid] for rid in ro_acc}
            dropped_channels = (
                (["shared"] if (shared_override is not None and not sh_acc) else [])
                + [f"routed:{rid}" for rid in routed_overrides if rid not in ro_acc]
                + [f"new:{nc['id']}" for nc in new_src if nc not in add_acc]
                + [c for c in card_lane_verdicts if c not in accepted])
            oldc, newc, clonec = _stage_pass_k(
                pool, sh2, ro2, add_acc, "p34_confirm", "confirm_base", "confirm_cand")
            tabc = _p34_task_table(oldc, newc, pool)
            net_c = round(sum(d["delta"] for d in tabc.values()), 4)
            loss_c = round(sum(max(0.0, -d["delta"]) for d in tabc.values()), 4)
            streg_c = sum(d["stable_reg"] for d in tabc.values())
            whole["confirm"] = {"net_gain": net_c, "loss": loss_c,
                                "stable_reg": streg_c, "tau": tau_global,
                                "rho": rho_global}
            if _p34_global_verdict(net_c, loss_c, tau_global, rho_global):
                accept = True
                committed_pkg = {
                    "shared": candidate_pkg.get("shared") if sh_acc else None,
                    "routed": {rid: candidate_pkg["routed"][rid] for rid in ro2},
                    "new": _teach_new_for(add_acc),
                }
                committed_new_ids = {nc["id"] for nc in add_acc}
                committed_runs = [(clonec, [list(t) for t in newc])]
                committed_trials = (clonec, newc)
                confirm_table = tabc if (v4_birth and add_acc) else {}
                whole["partial_commit"] = True
            else:
                whole["confirm_failed"] = True
        else:
            dropped_channels = list(rejected.keys())
    else:
        dropped_channels = list(rejected.keys())


    family_fr = {t: {"fix": d["stable_fix"], "regress": d["stable_reg"],
                     "old": d["old"], "new": d["new"]}
                 for t, d in fam.items()}
    whole.update({
        "case_level": True, "p34": True, "fused": True, "stage": 2,
        "stage1": s1_rep,
        "fix": stfix_global, "regress": streg_global,
        "net_gain": net_global, "loss": loss_global,
        "delta_mean": round(net_global / max(1, n_pool), 4),
        "s_hat": round(s_hat, 4), "n_control_tasks": n_ctrl,
        "channel_verdicts": channel_verdicts,
        "family_fr": family_fr,



        "task_table": confirm_table or table,
        "tau": {"family": tau_family, "global": tau_global,
                "rho_family": rho_family, "rho_global": rho_global},
        "K": K, "temperature": temp,
        "routable_ok": (new_routability is None or new_routability > 0.0),
        "new_routability": new_routability,
        "ledger": dict(ledger),
    })
    if pool_env is not None:
        close_env(pool_env)
    kept_new = [nc for nc in add_routed if nc["id"] in committed_new_ids] if accept else []
    tot_b = ledger["baseline"] + ledger["confirm_base"]
    tot_c = ledger["candidate"] + ledger["confirm_cand"]
    chan_str = "|".join(
        f"{c}:{'pass' if v.get('accept') else 'fail'}"
        for c, v in channel_verdicts.items())
    print(f"    [gate:p34] K={K} temp={temp} rollouts: baseline={tot_b} "
          f"candidate={tot_c} TOTAL={tot_b + tot_c} "
          f"net={net_global} loss={loss_global} "
          f"channels={chan_str} "
          f"decision={'ACCEPT' if accept else 'REJECT'}"
          f"{(' partial:' + ','.join(dropped_channels)) if (dropped_channels and accept) else ''}",
          flush=True)
    return GateResult(
        accept=accept, local=[], whole=whole,
        new_candidate_ids=[nc["id"] for nc in add_routed],
        new_candidates=kept_new,
        committed_pkg=committed_pkg if accept else None,
        dropped_channels=dropped_channels if not accept or whole.get("partial_commit") else [],
        skipped_unchanged=skipped_unchanged,
        committed_runs=(committed_runs if accept else []),
        committed_trials=(committed_trials if accept else None),
        family_scores={t: {"old": d["old"], "new": d["new"], "n": d["n"]}
                       for t, d in fam.items()},
    )


def _routed_of(tid: str, new_trials: list[list[dict]],
               old_trials: list[list[dict]]) -> str:
    """The expert a task was routed to (cache-frozen ⇒ identical across
    baseline/candidate and trials)."""
    for trials in (new_trials, old_trials):
        for tr in trials:
            for r in tr:
                if str(r.get("id")) == tid and r.get("routed_id"):
                    return str(r["routed_id"])
    return ""

























def _family_pool_items(pool: list[dict], fam: str) -> list[dict]:
    """The fixed pool tasks of one family (family-normalized)."""
    from .sampler import _norm_family
    want = _norm_family(fam)
    return [it for it in pool if _norm_family(_task_type_of(it)) == want]


def _restrict_trials(trials: list[list[dict]], ids: set[str]) -> list[list[dict]]:
    return [[r for r in tr if str(r.get("id")) in ids] for tr in trials]


def _ncfg_no_cache(cfg):
    """A shallow cfg copy with router caching off (dry-run routing must not
    read or write the cache)."""
    import copy as _copy
    c = _copy.copy(cfg)
    c.router_cache = False
    return c


def _birth_routability(lib_clone, nc: dict, family_items: list[dict],
                       router, cfg,
                       collect_ids: bool = False) -> tuple:
    """Implementation of birth routability."""
    cfg_nc = _ncfg_no_cache(cfg)
    hits = 0
    captured: set[str] = set()
    for it in family_items:
        try:
            rid = router.route_top1(_goal_of(it), lib_clone, cfg_nc)
        except Exception:  # noqa: BLE001
            rid = None
        if rid == nc["id"]:
            hits += 1
            captured.add(str(it.get("id")))
    if collect_ids:
        return hits, len(family_items), captured
    return hits, len(family_items)


def _rewrite_route_card_for(nc: dict, family_items: list[dict], cfg) -> dict:
    """One route-card rewrite attempt for a birth candidate whose card the
    router doesn't hit (名字不好不杀内容 — the routing-card lane)."""
    from .router import generate_route_card
    descs = [_goal_of(it) for it in family_items[:8]]
    try:
        return generate_route_card(nc.get("content", ""), descs) or {}
    except Exception:  # noqa: BLE001
        return {}


def _birth_ab_verdict(*, nc: dict, library, cfg, router, pool: list[dict],
                      epoch_dir: str, env, ledger: dict, store, epoch: int,
                      base_shared: str | None, tag: str,
                      base_trials: list[list[dict]] | None = None) -> dict:
    """Direct family A/B for ONE birth candidate.

    arm0 = current library (with `base_shared` when given — cold start uses
    the accepted shared), arm1 = library + candidate, both on the family's
    fixed 8 pool tasks, K trials @ gate temperature. The paired delta on the
    SAME tasks with the SAME shared is the candidate's marginal contribution
    — no ŝ subtraction, no support∩pool.

    ``base_trials``: precomputed arm0 K-trials over the full pool (cold
    start reuses the shared-only pass — zero extra baseline rollouts).
    Returns the channel verdict dict.
    """
    from .sampler import _norm_family
    K = max(1, int(getattr(cfg, "gate_trials_k", 1) or 1))
    temp = getattr(cfg, "gate_temperature", None)
    tau_family = float(getattr(cfg, "tau_family", 2.0))
    rho_family = float(getattr(cfg, "rho_family", 1.0))
    min_stable_fix = int(getattr(cfg, "family_min_stable_fix", 1))
    rmin = int(getattr(cfg, "birth_routability_min", 6))
    fam = _norm_family(str(nc.get("family") or ""))
    v: dict = {"family": fam, "lane": "birth_ab", "tau": tau_family,
               "rho": rho_family}
    if not fam or fam == "_unknown_":
        v.update({"accept": False,
                  "why": "birth candidate lacks a DECLARED family (v4 "
                         "abolished support∩pool guessing)"})
        return v
    fam_items = _family_pool_items(pool, fam)
    if not fam_items:
        v.update({"accept": False,
                  "why": f"no pool tasks for family {fam} — cannot measure"})
        return v
    fam_ids = {str(it["id"]) for it in fam_items}
    subset_gf = [str(it["gamefile"]) for it in fam_items]


    old_trials: list[list[dict]] = []
    if base_trials is not None:
        old_trials = _restrict_trials(base_trials, fam_ids)
    else:
        missing = list(fam_items)
        if store is not None:
            valid, missing = store.valid_for_trials(library, fam_items, K)
            old_trials = [[valid[str(it["id"])][k_i] for it in fam_items
                           if str(it["id"]) in valid] for k_i in range(K)]
        if missing:
            fresh_trials: list[list[dict]] = []
            for k_i in range(K):
                d = os.path.join(epoch_dir, f"{tag}_base_k{k_i}")
                os.makedirs(d, exist_ok=True)
                if env is not None:
                    res = rollout_on_env(env, missing, library=library,
                                         router=router, cfg=cfg, out_dir=d,
                                         temperature=temp, subset_gamefiles=[
                                             str(it["gamefile"]) for it in missing])
                else:
                    res = _run_fresh_env(missing, library, router, cfg, d)
                fresh_trials.append(res)
                ledger["baseline"] += len(res)
                if len(old_trials) <= k_i:
                    old_trials.append(res)
                else:
                    old_trials[k_i] = old_trials[k_i] + res
            if store is not None:
                store.record_trials(library, fresh_trials, epoch, tasks=missing)
        old_trials = _restrict_trials(old_trials, fam_ids)

    clone = library.eval_clone(
        shared_override=(base_shared if base_shared is not None else None),
        add_routed=[nc])
    new_trials: list[list[dict]] = []
    for k_i in range(K):
        d = os.path.join(epoch_dir, f"{tag}_cand_k{k_i}")
        os.makedirs(d, exist_ok=True)
        if env is not None:
            res = rollout_on_env(env, fam_items, library=clone, router=router,
                                 cfg=cfg, out_dir=d, temperature=temp,
                                 subset_gamefiles=subset_gf)
        else:
            res = _run_fresh_env(fam_items, clone, router, cfg, d)
        ledger["candidate"] += len(res)
        new_trials.append(res)
    try:
        with open(os.path.join(epoch_dir, f"{tag}_trials.json"), "w") as f:
            json.dump({"baseline": old_trials, "candidate": new_trials},
                      f, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        pass
    table = _p34_task_table(old_trials, new_trials, fam_items)
    fam_m = _p34_family_metrics(table).get(fam)
    if fam_m is None or fam_m.get("n", 0) == 0:
        v.update({"accept": False, "why": f"family {fam} table empty"})
        return v

    hits, n_f = _birth_routability(clone, nc, fam_items, router, cfg)
    if hits < rmin:
        card = _rewrite_route_card_for(nc, fam_items, cfg)
        if card.get("route_card"):
            nc2 = {**nc, "route_card": card["route_card"],
                   "signature_keywords": card.get("signature_keywords",
                                                  nc.get("signature_keywords", []))}
            clone2 = library.eval_clone(
                shared_override=(base_shared if base_shared is not None else None),
                add_routed=[nc2])
            hits2, _ = _birth_routability(clone2, nc2, fam_items, router, cfg)
            if hits2 > hits:
                hits = hits2
                nc.update({"route_card": nc2["route_card"],
                           "signature_keywords": nc2["signature_keywords"]})
                v["route_card_rewritten"] = True
    rout_ok = hits >= rmin
    acc = bool(_p34_family_verdict(fam_m, 0.0, tau_family, rho_family,
                                   min_stable_fix) and rout_ok)
    v.update({
        "accept": acc, "net_gain_adj": fam_m["net"], "loss": fam_m["loss"],
        "stable_fix": fam_m["stable_fix"], "stable_reg": fam_m["stable_reg"],
        "old": fam_m["old"], "new": fam_m["new"], "n": fam_m["n"],
        "s_hat": 0.0, "routability_hits": hits, "routability_n": n_f,
        "routability_min": rmin, "routable_ok": rout_ok,
        "basis": f"direct family A/B on {n_f} pool tasks (v4)",
    })
    if not acc:
        v["why"] = ("family verdict failed" if not _p34_family_verdict(
            fam_m, 0.0, tau_family, rho_family, min_stable_fix)
            else f"routability {hits}/{n_f} < {rmin}")
    return v


def _evaluate_cold_start_v4(*, candidate_pkg, library, cfg, router, pool,
                            epoch_dir, skipped_unchanged, shared_override,
                            add_routed) -> GateResult:
    """Implementation of evaluate cold start v4."""
    K = max(1, int(getattr(cfg, "gate_trials_k", 1) or 1))
    temp = getattr(cfg, "gate_temperature", None)
    tau_global = float(getattr(cfg, "tau_global", 3.0))
    rho_global = float(getattr(cfg, "rho_global", 2.0))
    ledger = {"baseline": 0, "candidate": 0}
    env = None
    try:
        env = build_env_for_items(pool, len(pool), cfg.seed)
    except Exception:  # noqa: BLE001
        env = None

    def _k_trials(lib, items, tag):
        trials = []
        for k_i in range(K):
            d = os.path.join(epoch_dir, f"{tag}_k{k_i}")
            os.makedirs(d, exist_ok=True)
            if env is not None:
                res = rollout_on_env(env, items, library=lib, router=router,
                                     cfg=cfg, out_dir=d, temperature=temp,
                                     subset_gamefiles=[str(it["gamefile"])
                                                       for it in items])
            else:
                res = _run_fresh_env(items, lib, router, cfg, d)
            trials.append(res)
        return trials

    channel_verdicts: dict[str, dict] = {}

    clone_empty = library.eval_clone(shared_override="")
    trials_empty = _k_trials(clone_empty, pool, "cs_empty")
    ledger["baseline"] += K * len(pool)
    shared_acc = False
    trials_shared = None
    if shared_override is not None:
        clone_shared = library.eval_clone(shared_override=shared_override)
        trials_shared = _k_trials(clone_shared, pool, "cs_shared")
        ledger["candidate"] += K * len(pool)
        tab = _p34_task_table(trials_empty, trials_shared, pool)
        net = round(sum(d["delta"] for d in tab.values()), 4)
        loss = round(sum(max(0.0, -d["delta"]) for d in tab.values()), 4)
        shared_acc = bool(_p34_global_verdict(net, loss, tau_global, rho_global))
        channel_verdicts["shared"] = {
            "accept": shared_acc, "net_gain": net, "loss": loss,
            "tau": tau_global, "rho": rho_global,
            "basis": "cold-start stage A: empty vs shared-only (direct)"}
    base_shared = shared_override if (shared_acc and shared_override is not None) \
        else (library.shared.content or "")


    acc_new: list[dict] = []
    base_trials = trials_shared if (shared_acc and trials_shared is not None) \
        else trials_empty
    for i, nc in enumerate(add_routed):
        v = _birth_ab_verdict(nc=nc, library=library, cfg=cfg, router=router,
                              pool=pool, epoch_dir=epoch_dir, env=env,
                              ledger=ledger, store=None, epoch=0,
                              base_shared=base_shared, tag=f"cs_birth{i:02d}",
                              base_trials=base_trials)
        channel_verdicts[f"new:{nc['id']}"] = v
        if v.get("accept"):
            acc_new.append(nc)


    committed_pkg = None
    committed_trials = None
    committed_runs: list = []
    accept = bool(shared_acc or acc_new)
    dropped = [c for c, v in channel_verdicts.items() if not v.get("accept")]
    if accept:
        committed_pkg = {
            "shared": candidate_pkg.get("shared") if shared_acc else None,
            "routed": {},
            "new": [nc for nc in candidate_pkg.get("new", [])
                    if (nc.get("content") or "").strip() in
                    {(a.get("content") or "").strip() for a in acc_new}],
        }
        commit_clone = library.eval_clone(
            shared_override=(base_shared if shared_acc else None),
            add_routed=acc_new)
        trials_commit = _k_trials(commit_clone, pool, "cs_commit")
        ledger["candidate"] += K * len(pool)
        committed_runs = [(commit_clone, [list(t) for t in trials_commit])]
        committed_trials = (commit_clone, trials_commit)
    fam_commit = {}
    tab_commit: dict = {}
    if committed_trials is not None:
        tab_commit = _p34_task_table(trials_empty, committed_trials[1], pool)
        fam_commit = _p34_family_metrics(tab_commit)
    whole = {
        "case_level": True, "p34": True, "v4": True, "fused": True,
        "cold_start_sequenced": True,
        "channel_verdicts": channel_verdicts,
        "family_fr": {t: {"fix": d["stable_fix"], "regress": d["stable_reg"],
                          "old": d["old"], "new": d["new"]}
                      for t, d in fam_commit.items()},
        "net_gain": round(sum(d["delta"] for d in tab_commit.values()), 4),
        "task_table": tab_commit,
        "ledger": dict(ledger), "K": K, "temperature": temp,
    }
    if env is not None:
        close_env(env)
    chan_str = "|".join(f"{c}:{'pass' if v.get('accept') else 'fail'}"
                        for c, v in channel_verdicts.items())
    print(f"    [gate:v4-coldstart] shared={'pass' if shared_acc else 'fail'} "
          f"births={len(acc_new)}/{len(add_routed)} channels={chan_str} "
          f"decision={'ACCEPT' if accept else 'REJECT'}", flush=True)
    return GateResult(
        accept=accept, local=[], whole=whole,
        new_candidate_ids=[nc["id"] for nc in add_routed],
        new_candidates=(acc_new if accept else []),
        committed_pkg=committed_pkg,
        dropped_channels=(dropped if accept else list(channel_verdicts)),
        skipped_unchanged=skipped_unchanged,
        committed_runs=committed_runs,
        committed_trials=committed_trials,
        family_scores={t: {"old": d["old"], "new": d["new"], "n": d["n"]}
                       for t, d in fam_commit.items()},
    )


def _family_section_verdict(*, library, cfg, router, pool, epoch_dir, env,
                            store, epoch, shared_override, fam,
                            ledger) -> dict:
    """Shared family-section lane — judged ONLY on the family's 8
    tasks + a cross-family regress probe (1-2 tasks per other family)."""
    from .sampler import _norm_family
    K = max(1, int(getattr(cfg, "gate_trials_k", 1) or 1))
    temp = getattr(cfg, "gate_temperature", None)
    tau_family = float(getattr(cfg, "tau_family", 2.0))
    rho_family = float(getattr(cfg, "rho_family", 1.0))
    min_stable_fix = int(getattr(cfg, "family_min_stable_fix", 1))
    fam = _norm_family(fam)
    fam_items = _family_pool_items(pool, fam)
    ctrl_items = [it for it in pool
                  if _norm_family(_task_type_of(it)) != fam]
    ctrl_items = ctrl_items[:min(8, len(ctrl_items))]
    probe = fam_items + ctrl_items
    probe_ids = {str(it["id"]) for it in probe}
    subset_gf = [str(it["gamefile"]) for it in probe]
    v: dict = {"family": fam, "lane": "family_section", "tau": tau_family,
               "rho": rho_family}
    if not fam_items:
        v.update({"accept": False, "why": f"no pool tasks for family {fam}"})
        return v

    old_trials: list[list[dict]] = []
    missing = list(probe)
    if store is not None:
        valid, missing = store.valid_for_trials(library, probe, K)
        old_trials = [[valid[str(it["id"])][k_i] for it in probe
                       if str(it["id"]) in valid] for k_i in range(K)]
    if missing:
        fresh_trials: list[list[dict]] = []
        for k_i in range(K):
            d = os.path.join(epoch_dir, f"famsec_base_k{k_i}")
            os.makedirs(d, exist_ok=True)
            if env is not None:
                res = rollout_on_env(env, missing, library=library,
                                     router=router, cfg=cfg, out_dir=d,
                                     temperature=temp, subset_gamefiles=[
                                         str(it["gamefile"]) for it in missing])
            else:
                res = _run_fresh_env(missing, library, router, cfg, d)
            fresh_trials.append(res)
            ledger["baseline"] += len(res)
            if len(old_trials) <= k_i:
                old_trials.append(res)
            else:
                old_trials[k_i] = old_trials[k_i] + res
        if store is not None:
            store.record_trials(library, fresh_trials, epoch, tasks=missing)
    clone = library.eval_clone(shared_override=shared_override)
    new_trials: list[list[dict]] = []
    for k_i in range(K):
        d = os.path.join(epoch_dir, f"famsec_cand_k{k_i}")
        os.makedirs(d, exist_ok=True)
        if env is not None:
            res = rollout_on_env(env, probe, library=clone, router=router,
                                 cfg=cfg, out_dir=d, temperature=temp,
                                 subset_gamefiles=subset_gf)
        else:
            res = _run_fresh_env(probe, clone, router, cfg, d)
        ledger["candidate"] += len(res)
        new_trials.append(res)
    try:
        with open(os.path.join(epoch_dir, "famsec_trials.json"), "w") as f:
            json.dump({"baseline": old_trials, "candidate": new_trials},
                      f, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        pass
    table = _p34_task_table(_restrict_trials(old_trials, probe_ids),
                            _restrict_trials(new_trials, probe_ids), probe)
    fam_m = _p34_family_metrics(table).get(fam)
    ctrl_streg = sum(1 for tid, d in table.items()
                     if d["task_type"] != fam and d["stable_reg"])



    ctrl_harmed = sum(1 for tid, d in table.items()
                      if d["task_type"] != fam
                      and _qa_flips(float(d["old_avg"]),
                                    float(d["new_avg"])) < 0)
    if fam_m is None or fam_m.get("n", 0) == 0:
        v.update({"accept": False, "why": f"family {fam} table empty"})
        return v


    _qa_sign_fs = (_qa_family_trial_sign(
        _restrict_trials(old_trials, probe_ids),
        _restrict_trials(new_trials, probe_ids), probe, fam)
        if getattr(cfg, "qa_margin_gate", False) else None)
    acc = bool(_p34_family_verdict(fam_m, 0.0, tau_family, rho_family,
                                   min_stable_fix,
                                   qa_sign=_qa_sign_fs, qa_cfg=cfg)
               and ctrl_streg <= max(1, int(rho_family)))
    if acc and getattr(cfg, "qa_family_scoped_gate", False):
        acc = bool(ctrl_harmed == 0)
    v.update({
        "accept": acc, "net_gain_adj": fam_m["net"], "loss": fam_m["loss"],
        "stable_fix": fam_m["stable_fix"], "stable_reg": fam_m["stable_reg"],
        "cured": int(fam_m.get("cured", 0)),
        "harmed": int(fam_m.get("harmed", 0)),
        "control_stable_reg": ctrl_streg, "control_harmed": ctrl_harmed,
        **({"qa_sign": round(_qa_sign_fs, 3)}
           if _qa_sign_fs is not None else {}),
        "basis": f"family-section lane: judged on {fam_m['n']} {fam} tasks "
                 f"+ {len(ctrl_items)} cross-family controls (v4)",
        "probe_trials": {"baseline": _restrict_trials(old_trials, probe_ids),
                         "candidate": _restrict_trials(new_trials, probe_ids)},
        "task_table": table,
    })
    if not acc:
        v["why"] = (f"control stable_reg={ctrl_streg}"
                    if ctrl_streg > max(1, int(rho_family))
                    else "family verdict failed")
    return v


def _routing_card_dry_run(*, library, cfg, router, pool, rid: str,
                          ov: dict) -> dict:
    """Routing-card lane: ZERO-rollout verdict for a card-only change.
    Compare family alignment (route vs true family) before/after over the
    whole pool; require the changed expert to hit ≥ birth_routability_min of
    its own family's pool tasks and global alignment to not drop."""
    from .sampler import _norm_family
    rmin = int(getattr(cfg, "birth_routability_min", 6))
    r = library.by_id(rid)
    v: dict = {"lane": "routing_card", "family": "", "accept": False}
    if r is None:
        v["why"] = "missing expert"
        return v
    fam = _dominant_type_of(library, rid, cfg)
    v["family"] = fam
    cfg_nc = _ncfg_no_cache(cfg)

    def _align(lib) -> tuple[int, dict]:
        total = 0
        per_fam: dict[str, list[int]] = {}
        for it in pool:
            tf = _norm_family(_task_type_of(it))
            try:
                got = router.route_top1(_goal_of(it), lib, cfg_nc)
            except Exception:  # noqa: BLE001
                got = None
            gf = _dominant_type_of(lib, got, cfg) if got else ""
            d = per_fam.setdefault(tf, [0, 0])
            d[1] += 1
            if gf == tf:
                d[0] += 1
                total += 1
        return total, per_fam

    before_total, before_fam = _align(library.eval_clone())
    clone = library.eval_clone(routed_overrides={rid: {
        "content": r.content, "route_card": ov.get("route_card", r.route_card),
        "signature_keywords": ov.get("signature_keywords",
                                     r.signature_keywords)}})
    after_total, after_fam = _align(clone)
    own = after_fam.get(fam, [0, 0])
    own_ok = own[0] >= rmin if fam else True
    acc = bool(after_total >= before_total and own_ok)
    v.update({
        "accept": acc,
        "align_before": before_total, "align_after": after_total,
        "own_family_hits": own[0] if fam else None,
        "own_family_n": own[1] if fam else None,
        "routability_min": rmin,
        "per_family_before": {t: d[0] for t, d in before_fam.items()},
        "per_family_after": {t: d[0] for t, d in after_fam.items()},
        "basis": "zero-rollout routing dry-run over the pool (v4)",
    })
    if not acc:
        v["why"] = (f"own-family hits {own[0]}/{own[1]} < {rmin}"
                    if not own_ok else
                    f"global alignment dropped {before_total}→{after_total}")
    return v


def calibrate_gate_noise(library, cfg, router, pool: list[dict],
                         epoch_dir: str) -> dict:
    """Calibrate gate noise."""
    K = max(1, int(getattr(cfg, "gate_trials_k", 1) or 1))
    temp = getattr(cfg, "gate_temperature", None)
    os.makedirs(epoch_dir, exist_ok=True)

    import copy as _copy
    cfg = _copy.copy(cfg)
    cfg.router_cache = False
    env = None
    try:
        env = build_env_for_items(pool, len(pool), cfg.seed)
    except Exception:  # noqa: BLE001
        env = None
    try:
        passes = []
        for p in range(2):
            trials = []
            for k_i in range(K):
                d = os.path.join(epoch_dir, f"calib_pass{p}_k{k_i}")
                os.makedirs(d, exist_ok=True)
                if env is not None:
                    res = rollout_on_env(env, pool, library=library, router=router,
                                         cfg=cfg, out_dir=d, temperature=temp)
                else:
                    res = _run_fresh_env(pool, library, router, cfg, d)
                trials.append(res)
            passes.append(trials)
    finally:
        if env is not None:
            close_env(env)



    def _stable_state(trials: list[list[dict]]) -> dict[str, float]:
        scores: dict[str, list[float]] = {}
        for tr in trials:
            for r in tr:
                scores.setdefault(str(r["id"]), []).append(float(r.get("hard", 0)))
        out: dict[str, float] = {}
        for tid, vs in scores.items():
            if len(vs) < K:
                continue
            out[tid] = 1.0 if all(v == 1 for v in vs) else (
                0.0 if all(v == 0 for v in vs) else 0.5)
        return out

    s0, s1 = _stable_state(passes[0]), _stable_state(passes[1])
    common = sorted(set(s0) & set(s1))
    flips = [tid for tid in common if s0[tid] != s1[tid]]

    hard_flips = [tid for tid in flips
                  if {s0[tid], s1[tid]} == {0.0, 1.0}]
    flip_rate = len(flips) / max(1, len(common))
    hard_flip_rate = len(hard_flips) / max(1, len(common))


    def _trial_mean(trials, tid):
        vs = []
        for tr in trials:
            for r in tr:
                if str(r.get("id")) == tid:
                    vs.append(float(r.get("hard", 0)))
        return (sum(vs) / len(vs)) if vs else None

    type_of = {str(it["id"]): _task_type_of(it) for it in pool}
    fam_spur: dict[str, dict] = {}
    spur_global = 0.0
    spur_loss_global = 0.0
    for tid in common:
        m0, m1 = _trial_mean(passes[0], tid), _trial_mean(passes[1], tid)
        if m0 is None or m1 is None:
            continue
        delta = m1 - m0
        spur_global += delta
        spur_loss_global += max(0.0, -delta)
        f = fam_spur.setdefault(type_of.get(tid, "_unknown_"),
                                {"net": 0.0, "loss": 0.0, "n": 0})
        f["net"] += delta
        f["loss"] += max(0.0, -delta)
        f["n"] += 1
    worst_fam_net = max((abs(f["net"]) for f in fam_spur.values()), default=0.0)
    worst_fam_loss = max((f["loss"] for f in fam_spur.values()), default=0.0)
    import math as _math
    tau_family = max(1.0, _math.ceil(worst_fam_net))
    rho_family = max(1.0, _math.ceil(worst_fam_loss))
    tau_global = max(2.0, _math.ceil(abs(spur_global)))
    rho_global = max(2.0, _math.ceil(spur_loss_global))
    verdict = "go" if hard_flip_rate <= 0.08 else (
        "escalate_k" if hard_flip_rate <= 0.12 else "escalate_temp")
    rep = {
        "K": K, "temperature": temp, "n_tasks": len(common),
        "flip_rate": round(flip_rate, 4), "hard_flip_rate": round(hard_flip_rate, 4),
        "spurious_global_net": round(spur_global, 4),
        "spurious_global_loss": round(spur_loss_global, 4),
        "spurious_family": {t: {k: round(v, 4) for k, v in f.items()}
                            for t, f in fam_spur.items()},
        "tau_family": float(tau_family), "rho_family": float(rho_family),
        "tau_global": float(tau_global), "rho_global": float(rho_global),
        "verdict": verdict,
    }
    with open(os.path.join(epoch_dir, "calibration.json"), "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"    [calibrate] K={K} temp={temp}: flip_rate={flip_rate:.3f} "
          f"(hard {hard_flip_rate:.3f}) → τ_family={tau_family} "
          f"ρ_family={rho_family} τ_global={tau_global} ρ_global={rho_global} "
          f"verdict={verdict}", flush=True)
    return rep


def _stage1_verdict_rule(items, old, new, *, cfg, cd, routable_ok):
    """Implementation of stage1 verdict rule."""
    z1 = getattr(cfg, "gate_stage1_z", 1.645)
    deltas = _paired_deltas(old, new)
    mean = _mean(deltas)
    se = _se(deltas)
    lcb1 = mean - z1 * se - cfg.beta_token * cd
    ucb1 = mean + z1 * se
    om = _result_map(old)
    old_cnt = sum(int(bool((om.get(str(r["id"])) or {}).get("hard", 0))) for r in new)
    new_cnt = sum(int(bool(r.get("hard", 0))) for r in new)
    neg = _negative_transfer(old, new)
    pt0_ok, _pt0 = _per_type_check(items, old, new, 0)


    s1_min = int(getattr(cfg, "gate_stage1_min_net_gain", 0) or 0)
    fix = regress = 0
    if s1_min > 0:
        fix, regress, _pf = _fix_regress(old, new, items)
    net_gain_ok = (fix - regress) >= s1_min
    rep = {"n": len(new), "delta_mean": round(mean, 4), "se": round(se, 4),
           "lcb1": round(lcb1, 4), "ucb1": round(ucb1, 4),
           "old_hard": old_cnt, "new_hard": new_cnt, "neg_xfer": neg,
           "per_type0_ok": pt0_ok, "stage1_fix": fix, "stage1_regress": regress,
           "stage1_net_gain": fix - regress, "stage1_net_gain_ok": net_gain_ok}
    if neg >= getattr(cfg, "gate_stage1_reject_neg_xfer", 6):
        return "reject", {**rep, "why": "neg_xfer past final cap (unrecoverable)"}
    if (lcb1 > 0 and pt0_ok and net_gain_ok
            and neg <= getattr(cfg, "gate_stage1_commit_neg_xfer", 2)
            and routable_ok):
        return "commit", {**rep, "why": "stage-1 conservative accept"}
    if ucb1 < 0:
        return "reject", {**rep, "why": "ucb<0 (no plausible recovery)"}
    if old_cnt - new_cnt >= getattr(cfg, "gate_stage1_reject_hard_drop", 4):
        return "reject", {**rep, "why": "hard regression too deep to plausibly recover"}
    return "continue", rep


def _final_verdict_rule(items, old, new, *, cfg, cd, delta_K, routable_ok,
                        ro_present, new_routability=None, bloat=None):
    """Implementation of final verdict rule."""
    deltas = _paired_deltas(old, new)
    lcb = _lcb(deltas, cfg.z_score(), cd, cfg.beta_token)
    old_hard, _ = compute_score(old)
    new_hard, _ = compute_score(new)
    hard_tol = 1.0 / max(1, len(items)) + 1e-9
    neg_xfer = _negative_transfer(old, new)
    hard_ok = new_hard >= old_hard - hard_tol
    case_level = getattr(cfg, "gate_case_level", False)
    fix = regress = 0
    per_family: dict[str, dict] = {}
    guard: dict = {}
    if case_level:
        fix, regress, per_family = _fix_regress(old, new, items)
        gpf = int(getattr(cfg, "guard_per_family", 0) or 0)
        if gpf > 0:
            guard = _guard_coverage(old, new, per_family, gpf)

    min_net = int(getattr(cfg, "gate_min_net_gain", 0) or 0)
    net_gain_ok = (fix - regress) >= min_net

    fb = int(getattr(cfg, "gate_family_regress_budget", 0) or 0)
    family_regress_ok = True
    family_regressions: dict[str, dict] = {}
    if case_level and per_family:
        for t, d in per_family.items():
            if (d.get("regress", 0) - d.get("fix", 0)) > fb:
                family_regress_ok = False
                family_regressions[t] = d
    reg_cap = int(getattr(cfg, "gate_reg_cap", getattr(cfg, "neg_xfer_cap", 5)))
    reg_cap_ok = regress <= reg_cap if case_level else (neg_xfer <= cfg.neg_xfer_cap)

    bloat_info = bloat or {}
    bloat_min = int(getattr(cfg, "gate_bloat_min_net_gain", 0) or 0)
    bloat_ratio = float(getattr(cfg, "gate_bloat_reject_ratio", 0) or 0)
    bloat_blocked = bool(bloat_info.get("blocked")) and bloat_ratio > 0 \
        and (fix - regress) < bloat_min


    net_positive = _mean(deltas) > 0
    per_type_ok, per_type = True, {}
    if getattr(cfg, "gate_per_type", False) and ro_present and not case_level:
        per_type_ok, per_type = _per_type_check(
            items, old, new, getattr(cfg, "per_type_tol_tasks", 1))

    if case_level:
        acc = bool(net_gain_ok and hard_ok and routable_ok and family_regress_ok
                   and reg_cap_ok and not bloat_blocked)
    else:
        acc = bool(net_positive and hard_ok and routable_ok and per_type_ok
                   and reg_cap_ok and not bloat_blocked)
    rep = {"n": len(new), "delta_mean": round(_mean(deltas), 4),
           "lcb": round(lcb, 4), "cost_delta": round(cd, 2),
           "anchor_old_hard": round(old_hard, 4),
           "anchor_new_hard": round(new_hard, 4),
           "hard_ok": hard_ok, "routable_ok": routable_ok,
           "net_positive": net_positive, "per_type_ok": per_type_ok,
           "neg_xfer": neg_xfer, "neg_xfer_cap": cfg.neg_xfer_cap,
           "delta_K": delta_K, "new_routability": new_routability}
    if case_level:
        rep.update({"case_level": True, "fix": fix, "regress": regress,
                    "net_gain": fix - regress, "net_gain_ok": net_gain_ok,
                    "family_regress_ok": family_regress_ok,
                    "reg_cap_ok": reg_cap_ok, "reg_cap": reg_cap,
                    "guard": guard, "family_fr": per_family})
        if family_regressions:
            rep["family_regressions"] = family_regressions
    if per_type:
        rep["per_type"] = per_type
    if bloat_info:
        rep["bloat"] = bloat_info
    if bloat_blocked:
        rep["bloat_blocked"] = True
    return acc, rep


def _attribute_rule(old, new, *, routed_overrides, shared_override, add_routed):
    """Implementation of attribute rule."""
    om = _result_map(old)
    groups: dict[str, list[float]] = {}
    for r in new:
        o = om.get(str(r["id"]))
        if o is None:
            continue
        rid = r.get("routed_id") or o.get("routed_id") or ""
        groups.setdefault(rid, []).append(
            float(r.get("hard", 0)) - float(o.get("hard", 0)))
    changed = set(routed_overrides)
    ctrl = [d for rid, ds in groups.items() if rid not in changed for d in ds]
    pooled = _mean([d for ds in groups.values() for d in ds])
    n_ctrl_fam = sum(1 for rid in groups if rid not in changed)
    if ctrl:
        s_hat = _mean(ctrl)
    else:




        s_hat = pooled
    attr: dict[str, float] = {}
    if shared_override is not None:
        attr["shared"] = round(s_hat, 4)
    for rid in routed_overrides:
        ds = groups.get(rid)
        attr[f"routed:{rid}"] = round(_mean(ds) - s_hat, 4) if ds else 0.0
    for a in add_routed:
        ds = groups.get(a["id"])
        attr[f"new:{a['id']}"] = round(_mean(ds) - s_hat, 4) if ds else 0.0
    meta = {"s_hat": round(s_hat, 4), "control_families": n_ctrl_fam,
            "control_tasks": len(ctrl), "pooled_delta": round(pooled, 4),
            "identifiable": bool(ctrl)}
    return attr, meta


def _bloat_for_subset(library: SkillLibrary, sh_ov: str | None,
                      ro_ov: dict[str, dict], add_rt: list[dict], cfg) -> dict:
    """Implementation of bloat for subset."""
    ratio = float(getattr(cfg, "gate_bloat_reject_ratio", 0) or 0)
    if ratio <= 0:
        return {"blocked": False, "max_ratio": 0.0, "channels": {}}
    growths: dict[str, float] = {}
    if sh_ov is not None:
        cur = len(library.shared.content or "")
        if cur > 0 and len(sh_ov) > cur:
            growths["shared"] = len(sh_ov) / cur
    for rid, ov in (ro_ov or {}).items():
        r = library.by_id(rid)
        cur = len(r.content) if r else 0
        new = len(ov.get("content") or "")
        if cur > 0 and new > cur:
            growths[f"routed:{rid}"] = new / cur
    rmax = int(getattr(cfg, "routed_max_chars", 0) or 0)
    for a in add_rt or []:
        new = len(a.get("content") or "")
        if rmax > 0 and new > rmax * ratio:
            growths[f"new:{a.get('id')}"] = new / rmax
    max_ratio = max(growths.values()) if growths else 0.0
    return {"blocked": max_ratio > ratio, "max_ratio": round(max_ratio, 3),
            "channels": {k: round(v, 3) for k, v in growths.items()}}


def _stage_split(pool: list[dict], stage1_ids: set[str] | None,
                 ) -> tuple[list[dict], list[dict]]:
    """Val half (stage 1) / train half (stage 2). The trainer builds the pool as
    val_fold + train_gate, so explicit ids are the primary split and pool order
    (val first) the fallback — gamefile paths do NOT discriminate (both folds
    reference /train/ game files, verified on disk)."""
    if stage1_ids:
        s1 = [it for it in pool if str(it["id"]) in stage1_ids]
        s2 = [it for it in pool if str(it["id"]) not in stage1_ids]


        if len(s1) >= (3 * len(pool)) // 8 and len(s2) >= (3 * len(pool)) // 8:
            return s1, s2
    half = len(pool) // 2
    return pool[:half], pool[half:]


def _run_fresh_env(items, library, router, cfg, out_dir, temperature=None):
    """Run `items` on a dedicated env built for exactly these gamefiles —
    rollout_on_env runs EVERY gamefile in the manager, so a subset of a bigger
    env would bill the whole pool."""
    env = build_env_for_items(items, len(items), cfg.seed)
    try:
        os.makedirs(out_dir, exist_ok=True)
        return rollout_on_env(
            env, items, library=library, router=router, cfg=cfg, out_dir=out_dir,
            temperature=(getattr(cfg, "gate_temperature", None)
                         if temperature is None else temperature))
    finally:
        close_env(env)


def _se(deltas: list[float]) -> float:
    n = len(deltas)
    if n < 2:
        return 0.0
    mean = sum(deltas) / n
    var = sum((d - mean) ** 2 for d in deltas) / (n - 1)
    return math.sqrt(var / n)




def _library_fingerprint(library: SkillLibrary, pool_ids: list[str]) -> str:
    """Implementation of library fingerprint."""
    import hashlib
    h = hashlib.sha1()
    h.update((library.shared.content or "").encode("utf-8"))
    for r in sorted(library.active, key=lambda x: x.id):
        h.update(r.id.encode("utf-8"))
        h.update(b"\x00")
        h.update((r.content or "").encode("utf-8"))
        h.update(b"\x00")
        h.update((r.route_card or "").encode("utf-8"))
        h.update(b"\x00")
    for pid in sorted(pool_ids):
        h.update(str(pid).encode("utf-8"))
        h.update(b"\x01")
    return h.hexdigest()[:16]


def _dominant_type_of(library: SkillLibrary, rid: str, cfg=None) -> str:
    """Dominant type of."""
    from collections import Counter

    from .sampler import _norm_family
    if cfg is not None and getattr(cfg, "v13_attr_family_field", False):
        r = library.by_id(rid)
        fam_field = str(getattr(r, "family", "") or "") if r is not None else ""
        if fam_field:
            return _norm_family(fam_field)
    c = Counter(_norm_family(a.get("task_type")) for a in library.assignments
                if a.get("routed_id") == rid and a.get("task_type"))
    return c.most_common(1)[0][0] if c else ""


def _goal_of(item: dict) -> str:
    return str(item.get("task_description") or item.get("task_desc") or
               item.get("id") or "")


def _match(baseline_results: list[dict], item: dict) -> dict:
    iid = str(item["id"])
    for r in baseline_results:
        if str(r["id"]) == iid:
            return r
    return {"id": iid, "hard": 0}


def _gate_subset(pool: list[dict], writing_ids: set[str], n: int, *,
                 epoch: int = 0) -> list[dict]:
    """Stratified, source-isolated gate subset (uniform sample reserved from writing).

    Excludes any task that participated in writing the candidate (source
    isolation), then draws ``n`` tasks as evenly as possible across task types
    so the gate sees all ALF families. With the fixed val gate the pool is
    already source-isolated, so this just stratifies.
    """
    iso = [it for it in pool if str(it["id"]) not in writing_ids]
    if not iso:
        iso = list(pool)
    return stratified_subsample(iso, min(n, len(iso)), seed=epoch)


def _mean(xs: list[float]) -> float:
    return (sum(xs) / len(xs)) if xs else 0.0


def _negative_transfer(old: list[dict], new: list[dict]) -> int:
    om = _result_map(old)
    cnt = 0
    for r in new:
        o = om.get(str(r["id"]))
        if o is None:
            continue
        if float(o.get("hard", 0)) == 1 and float(r.get("hard", 0)) == 0:
            cnt += 1
    return cnt


def _fix_regress(old: list[dict], new: list[dict], items: list[dict] | None = None
                 ) -> tuple[int, int, dict[str, dict]]:
    """Implementation of fix regress."""
    om = _result_map(old)
    fix = 0
    regress = 0
    per_family: dict[str, dict] = {}
    for r in new:
        o = om.get(str(r["id"]))
        if o is None:
            continue
        ov = float(o.get("hard", 0))
        nv = float(r.get("hard", 0))


        tt = str(r.get("task_type") or "")
        if not tt and items:
            for it in items:
                if str(it.get("id")) == str(r["id"]):
                    tt = _task_type_of(it)
                    break
        d = per_family.setdefault(tt or "_unknown_", {"fix": 0, "regress": 0,
                                                      "old": 0, "new": 0})
        d["old"] += int(bool(ov))
        d["new"] += int(bool(nv))
        if ov == 0 and nv == 1:
            fix += 1
            d["fix"] += 1
        elif ov == 1 and nv == 0:
            regress += 1
            d["regress"] += 1
    return fix, regress, per_family


def _guard_coverage(old: list[dict], new: list[dict],
                    per_family: dict[str, dict], guard_per_family: int) -> dict:
    """Implementation of guard coverage."""
    om = _result_map(old)
    per_fam_pass: dict[str, int] = {}
    for r in new:
        o = om.get(str(r["id"]))
        if o is None:
            continue
        tt = str(r.get("task_type") or "_unknown_")
        if float(o.get("hard", 0)) == 1:
            per_fam_pass[tt] = per_fam_pass.get(tt, 0) + 1
    under = {t: c for t, c in per_fam_pass.items() if c < guard_per_family}
    flipped = {t: d["regress"] for t, d in per_family.items() if d.get("regress", 0)}
    return {"prev_pass_per_family": per_fam_pass,
            "under_guard": under,
            "guard_flips": flipped,
            "guard_per_family": guard_per_family}


def _per_type_check(items: list[dict], old: list[dict], new: list[dict],
                    tol_tasks: int = 1) -> tuple[bool, dict]:
    """Per type check."""
    from .sampler import _task_type_of
    type_of = {str(it["id"]): _task_type_of(it) for it in items}
    om = _result_map(old)
    per_type: dict[str, dict] = {}
    for r in new:
        iid = str(r["id"])
        t = type_of.get(iid)
        if t is None:
            continue
        d = per_type.setdefault(t, {"old": 0, "new": 0})
        d["new"] += int(bool(r.get("hard", 0)))
        o = om.get(iid)
        d["old"] += int(bool((o or {}).get("hard", 0)))
    regressions = {t: dict(d, dropped=d["old"] - d["new"])
                   for t, d in per_type.items() if d["new"] < d["old"] - tol_tasks}
    ok = not regressions
    detail = {**per_type}
    if regressions:
        detail["_regressions"] = regressions
    return ok, detail

















def _ratchet_rows(old_trials: list[list[dict]],
                  new_trials: list[list[dict]]) -> dict[str, dict]:
    """Per-task paired rows over K trials (both arms aligned by task id).

    A task missing from ANY trial of either arm is unpairable → excluded
    (same discipline as _p34_task_table). Returns {tid: {old: [K scores],
    new: [K scores]}}."""
    k = min(len(old_trials or [[]]), len(new_trials or [[]]))
    if k == 0:
        return {}
    ob = [_trial_scores(t) for t in old_trials[:k]]
    nb = [_trial_scores(t) for t in new_trials[:k]]
    ids = set(ob[0]) & set(nb[0])
    for m in ob[1:] + nb[1:]:
        ids &= set(m)
    rows: dict[str, dict] = {}
    for tid in sorted(ids):
        rows[tid] = {"old": [m[tid] for m in ob], "new": [m[tid] for m in nb]}



    def _viol_maps(trs):
        out = []
        for t in trs:
            m: dict[str, int] = {}
            for r in t or []:
                if not isinstance(r, dict) or "violations" not in r:
                    return None
                m[str(r.get("id"))] = int(r.get("violations") or 0)
            out.append(m)
        return out
    ob_v = _viol_maps(old_trials[:k])
    nb_v = _viol_maps(new_trials[:k])
    if ob_v is not None and nb_v is not None:
        for tid in rows:
            rows[tid]["old_viol"] = [m[tid] for m in ob_v]
            rows[tid]["new_viol"] = [m[tid] for m in nb_v]
    return rows


def _v12_tau_floor(cfg) -> float | None:
    """Implementation of v12 tau floor."""
    if getattr(cfg, "v12_measure_upgrade", False) and getattr(
            cfg, "v12_tau_floor", True):



        override = getattr(cfg, "ratchet_tau_override", None)
        if override is not None:
            return float(override)
        return float(getattr(cfg, "v6_ratchet_tau", 2.0) or 2.0)
    return None


def _family_ratchet_verdict(old_trials: list[list[dict]],
                            new_trials: list[list[dict]],
                            items: list[dict], rho_family: float,
                            anchor_ids: set[str] | None = None,
                            tau_floor: float | None = None,
                            min_stable_fix: int = 0,
                            qa_sign_min: float | None = None,
                            qa_max_stable_reg: int = 1,
                            qa_flip_min_net: int | None = None,
                            qa_flip_max_harm: int = 2,
                            qa_flip_ratio_cfg=None) -> dict:
    """Family ratchet verdict."""
    rows = _ratchet_rows(old_trials, new_trials)
    v: dict = {"lane": "family_ratchet", "accept": False,
               "rho_family": float(rho_family)}
    if not rows:
        v["why"] = "no pairable tasks between the two arms"
        return v
    base_total = sum(sum(r["old"]) for r in rows.values())
    cand_total = sum(sum(r["new"]) for r in rows.values())
    stable_reg = sum(1 for r in rows.values()
                     if all(x == 1 for x in r["old"])
                     and all(x == 0 for x in r["new"]))
    stable_fix = sum(1 for r in rows.values()
                     if all(x == 0 for x in r["old"])
                     and all(x == 1 for x in r["new"]))
    k = len(next(iter(rows.values()))["old"])
    per_task = {tid: {"old_avg": round(sum(r["old"]) / k, 4),
                      "new_avg": round(sum(r["new"]) / k, 4)}
                for tid, r in rows.items()}
    anchor_ids = anchor_ids or set()
    a_ids = {tid for tid in rows if tid in anchor_ids}
    r_ids = set(rows) - a_ids
    v.update({
        "n_tasks": len(rows), "K": k,
        "base_total": float(base_total), "cand_total": float(cand_total),
        "margin": float(cand_total - base_total),
        "stable_fix": int(stable_fix), "stable_reg": int(stable_reg),



        "fixed_task_ids": sorted(tid for tid, r in rows.items()
                                 if all(x == 0 for x in r["old"])
                                 and all(x == 1 for x in r["new"])),
        "regressed_task_ids": sorted(tid for tid, r in rows.items()
                                     if all(x == 1 for x in r["old"])
                                     and all(x == 0 for x in r["new"])),
        "base_anchor": float(sum(sum(rows[t]["old"]) for t in a_ids)),
        "cand_anchor": float(sum(sum(rows[t]["new"]) for t in a_ids)),
        "base_rotating": float(sum(sum(rows[t]["old"]) for t in r_ids)),
        "cand_rotating": float(sum(sum(rows[t]["new"]) for t in r_ids)),
        "per_task": per_task,
    })


    if all("old_viol" in r for r in rows.values()):
        v["base_violations"] = int(sum(sum(r["old_viol"])
                                       for r in rows.values()))
        v["cand_violations"] = int(sum(sum(r["new_viol"])
                                       for r in rows.values()))
    if cand_total <= base_total:
        v["why"] = (f"tie keeps the incumbent ({cand_total:g} == "
                    f"{base_total:g})" if cand_total == base_total
                    else f"candidate total {cand_total:g} < incumbent "
                         f"{base_total:g}")
        return v
    if tau_floor is not None and (cand_total - base_total) < tau_floor \
            and qa_flip_min_net is None:



        v["why"] = (f"margin {cand_total - base_total:g} below τ floor "
                    f"{tau_floor:g} (noise-band win — v12 tau floor)")
        v["tau_floor"] = float(tau_floor)
        return v
    if qa_sign_min is not None or qa_flip_min_net is not None:




        k_ = len(next(iter(rows.values()))["old"])
        pos = sum(1 for k_i in range(k_)
                  if sum(r["new"][k_i] - r["old"][k_i]
                         for r in rows.values()) > 0)
        sign_frac = pos / max(1, k_)
        v["qa_sign"] = round(sign_frac, 3)
        if qa_flip_min_net is not None:





            cured = sum(1 for r in rows.values()
                        if sum(r["old"]) * 2 < k_
                        and sum(r["new"]) * 2 >= k_)
            harmed = sum(1 for r in rows.values()
                         if sum(r["old"]) * 2 >= k_
                         and sum(r["new"]) * 2 < k_)
            v["cured"] = int(cured)
            v["harmed"] = int(harmed)
            v["cured_task_ids"] = sorted(
                tid for tid, r in rows.items()
                if sum(r["old"]) * 2 < k_ and sum(r["new"]) * 2 >= k_)
            v["harmed_task_ids"] = sorted(
                tid for tid, r in rows.items()
                if sum(r["old"]) * 2 >= k_ and sum(r["new"]) * 2 < k_)



            _ok, _why = _qa_flip_fuse(
                cured, harmed, len(rows), qa_flip_ratio_cfg,
                min_net=qa_flip_min_net, max_harm=qa_flip_max_harm)
            if not _ok:
                v["why"] = _why
                return v
            v["accept"] = True
            return v
        if stable_reg > qa_max_stable_reg:
            v["why"] = (f"one-sided fuse (qa): {stable_reg} stably-regressed "
                        f"tasks > qa_max_stable_reg={qa_max_stable_reg}")
            return v
        if sign_frac < qa_sign_min:
            v["why"] = (f"sign consistency {pos}/{k_} below "
                        f"{qa_sign_min:g} (margin win without direction "
                        f"agreement — noise)")
            return v
        v["accept"] = True
        return v
    if stable_reg > rho_family:
        v["why"] = (f"one-sided fuse: {stable_reg} stably-regressed tasks "
                    f"> ρ_family={rho_family:g}")
        return v




    if stable_fix < (min_stable_fix or 0):
        v["why"] = (f"stable_fix {stable_fix} < required "
                    f"{min_stable_fix} (margin-only win — no task reliably "
                    f"fixed on all K trials)")
        return v
    v["accept"] = True
    return v


def _v13_shared_tie_accept(v: dict, *, cfg, incumbent_text: str,
                           candidate_text: str) -> dict:
    """Implementation of v13 shared tie accept."""
    if not getattr(cfg, "v13_shared_tie_accept", False):
        return v
    if v.get("accept") or not v.get("n_tasks"):
        return v
    if v.get("cand_total") != v.get("base_total"):
        return v
    if v.get("stable_reg", 1) != 0:
        return v
    inc = str(incumbent_text or "")
    cand = str(candidate_text or "")
    if not inc or len(cand) > 1.25 * len(inc):
        return v
    v["accept"] = True
    v["v13_tie_accept"] = True
    v["why"] = (f"tie-accept: no stable regression, no bloat "
                f"({len(cand)} ≤ 1.25×{len(inc)}) — v13 shared lane")
    return v


def _shared_ratchet_verdict(old_trials: list[list[dict]],
                            new_trials: list[list[dict]],
                            items: list[dict], rho_global: float,
                            cfg=None, incumbent_text: str = "",
                            candidate_text: str = "") -> dict:
    """Shared ratchet verdict."""
    v = _family_ratchet_verdict(old_trials, new_trials, items, rho_global)
    v["lane"] = "shared_ratchet"
    v["rho_global"] = float(rho_global)




    if cfg is not None and (getattr(cfg, "qa_margin_gate", False)
                            or getattr(cfg, "qa_paired_flip_gate", False)):
        v = _family_ratchet_verdict(
            old_trials, new_trials, items, rho_global,
            qa_sign_min=float(getattr(cfg, "qa_gate_sign_min", 0.8) or 0.8),
            qa_max_stable_reg=int(getattr(cfg, "qa_gate_max_stable_reg", 1)
                                  or 0),

            qa_flip_min_net=(int(getattr(cfg, "qa_flip_min_net", 1) or 0)
                             if getattr(cfg, "qa_paired_flip_gate", False)
                             else None),
            qa_flip_max_harm=int(getattr(cfg, "qa_flip_max_harm", 2) or 0),

            qa_flip_ratio_cfg=(cfg if getattr(cfg, "qa_paired_flip_gate",
                                              False) else None))
        v["lane"] = "shared_ratchet"
        v["rho_global"] = float(rho_global)
    if cfg is not None:
        v = _v13_shared_tie_accept(v, cfg=cfg, incumbent_text=incumbent_text,
                                   candidate_text=candidate_text)
    if cfg is not None and getattr(cfg, "shared_abstain_gate", False):


        v = _sb_abstain_gate(v, old_trials, new_trials)
    return v


def _sb_abstain_gate(v: dict, old_trials: list[list[dict]],
                     new_trials: list[list[dict]]) -> dict:
    """Sb abstain gate."""
    abstain_ids: set[str] = set()
    for trial in new_trials:
        for r in trial:
            if not str(r.get("routed_id") or "") or \
                    str(r.get("routed_id")) == "none":
                abstain_ids.add(str(r.get("id")))
    if not abstain_ids:
        v["abstain_gate"] = {"n": 0, "inert": True}
        return v
    key = _gate_score_key()
    old_sum = new_sum = 0.0
    n_old = n_new = 0
    for trial in old_trials:
        for r in trial:
            if str(r.get("id")) in abstain_ids:
                old_sum += float(r.get(key, 0))
                n_old += 1
    for trial in new_trials:
        for r in trial:
            if str(r.get("id")) in abstain_ids:
                new_sum += float(r.get(key, 0))
                n_new += 1
    k_old = max(1, len(old_trials))
    k_new = max(1, len(new_trials))
    net = new_sum / k_new - old_sum / k_old
    v["abstain_gate"] = {"n": len(abstain_ids), "net": round(net, 4),
                         "old": round(old_sum / k_old, 4),
                         "new": round(new_sum / k_new, 4)}
    if net < 0 and v.get("accept"):
        v["accept"] = False
        v["why"] = (f"abstain_gate veto: shared candidate nets {net:+.2f} "
                    f"tasks on the {len(abstain_ids)}-task abstain control "
                    f"group (was: {v.get('why')})")
    return v


def _routing_hygiene_probe(lib_clone, new_rid: str, family: str,
                           pool: list[dict], router, cfg,
                           n: int = 8,
                           adjudicate_base=None,
                           adjudicate_out_dir: str = "") -> dict:
    """Implementation of routing hygiene probe."""
    from .sampler import _norm_family, same_family
    fam = _norm_family(family)
    protected_fams: set[str] = set()
    for r in lib_clone.active:
        ef = str(getattr(r, "family", "") or "")
        if not ef:
            ef = _dominant_type_of(lib_clone, r.id, cfg) or ""
        if ef and not same_family(ef, fam):
            protected_fams.add(_norm_family(ef))
    others = [it for it in pool
              if _norm_family(_task_type_of(it)) != fam][:max(1, n)]
    cfg_nc = _ncfg_no_cache(cfg)
    stolen: list[str] = []
    vacuum_taken: list[str] = []
    for it in others:
        try:
            rid = router.route_top1(_goal_of(it), lib_clone, cfg_nc)
        except Exception:  # noqa: BLE001
            rid = None
        if rid == new_rid:
            tfam = _norm_family(_task_type_of(it))
            if any(same_family(tfam, pf) for pf in protected_fams):
                stolen.append(str(it.get("id")))
            else:
                vacuum_taken.append(str(it.get("id")))
    acquitted: list[str] = []
    if stolen and adjudicate_base is not None \
            and getattr(cfg, "hygiene_steal_adjudicate", False):
        import tempfile
        by_id = {str(it.get("id")): it for it in pool}
        for tid in list(stolen):
            it = by_id.get(tid)
            if it is None:
                continue
            try:
                d = adjudicate_out_dir or tempfile.mkdtemp(prefix="hyg_adj_")
                os.makedirs(d, exist_ok=True)
                rc = _run_fresh_env([it], lib_clone, router, cfg,
                                    os.path.join(d, f"cand_{tid}"))
                rb = _run_fresh_env([it], adjudicate_base, router, cfg,
                                    os.path.join(d, f"base_{tid}"))
                hc = bool(rc and rc[0].get("hard"))
                hb = bool(rb and rb[0].get("hard"))
                if hc >= hb:
                    acquitted.append(tid)
            except Exception:  # noqa: BLE001 — adjudication failure keeps
                pass
        if acquitted:
            stolen = [t for t in stolen if t not in acquitted]
    return {"n_probed": len(others), "stolen": stolen,
            "vacuum_taken": vacuum_taken, "ok": not stolen,
            "acquitted": acquitted}


def _v15_tag_violations(res: list, out_dir: str, cfg) -> None:
    """Implementation of v15 tag violations."""
    if not getattr(cfg, "v15_compliance_scale", False):
        return
    try:
        from .attribution import load_conversation, violation_scan
        pred = os.path.join(out_dir, "predictions")
        for r in res:
            conv = load_conversation(pred, str(r.get("id")))
            r["violations"] = int(sum(len(v) for v in
                                      violation_scan(conv).values()))
    except Exception:  # noqa: BLE001
        pass


def _v5_k_trials(lib, items, K: int, temp, out_prefix: str, env, cfg,
                 router, ledger: dict | None, lkey: str) -> list[list[dict]]:
    """Implementation of v5 k trials."""
    trials: list[list[dict]] = []
    for k_i in range(K):
        d = os.path.join(out_prefix + f"_k{k_i}")
        os.makedirs(d, exist_ok=True)
        if env is not None:
            res = rollout_on_env(env, items, library=lib, router=router,
                                 cfg=cfg, out_dir=d, temperature=temp,
                                 subset_gamefiles=[str(it["gamefile"])
                                                   for it in items])
        else:
            res = _run_fresh_env(items, lib, router, cfg, d, temperature=temp)


        _v15_tag_violations(res, d, cfg)
        if ledger is not None:
            ledger[lkey] = int(ledger.get(lkey, 0)) + len(res)
        trials.append(res)
    return trials


def _v5_save_trials(epoch_dir: str, tag: str, old_trials, new_trials) -> None:
    try:
        with open(os.path.join(epoch_dir, f"{tag}_trials.json"), "w") as f:
            json.dump({"baseline": old_trials, "candidate": new_trials},
                      f, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001 — diagnostics only
        pass




def _ood_probe_check(lib_base, lib_cand, ood_items: list[dict], cfg,
                     router, epoch_dir: str, epoch: int,
                     family: str = "") -> dict:
    """Ood probe check."""
    if not ood_items:
        return {"ood_ok": True, "base_wins": 0, "cand_wins": 0,
                "regressed": 0, "probe_tasks": []}

    if getattr(cfg, "v11_coverage_first", False) and getattr(
            cfg, "v11_measure_fresh_route", True):



        import dataclasses as _dc
        cfg = _dc.replace(cfg, router_cache=False)

    import random
    pool = ood_items
    if family:
        from .sampler import family_alias
        als = family_alias(family)
        fam_pool = [it for it in ood_items
                    if str(it.get("task_type", "")).split("__")[-1] in als]
        if not fam_pool:






            from .sampler import _norm_family as _nf2
            from .sampler import _task_type_of as _tt2
            want2 = _nf2(family)
            fam_pool = [it for it in ood_items
                        if _nf2(_tt2(it)) == want2]
        if fam_pool:
            pool = fam_pool
        else:
            print(f"    [ood probe] no same-family tasks for {family} in "
                  f"the pool — falling back to cross-family sample",
                  flush=True)







    if getattr(cfg, "v12_measure_upgrade", False) and getattr(
            cfg, "v12_ood_probe_v2", False):
        return _ood_probe_check_v2(lib_base, lib_cand, pool, cfg,
                                   router, epoch_dir, epoch,
                                   family=family)

    rng = random.Random(epoch * 1000 + int(cfg.seed))
    probe = rng.sample(pool, min(cfg.ood_probe_per_check, len(pool)))
    probe_ids = [str(it.get("id")) for it in probe]

    print(f"    [ood probe] {family or 'cross-family'}: {len(probe)} tasks: "
          f"{probe_ids}", flush=True)





    env = build_env_for_items(probe, len(probe), cfg.seed)
    try:
        probe_gfs = [str(it["gamefile"]) for it in probe]


        base_dir = os.path.join(epoch_dir, "ood_probe_base")
        os.makedirs(base_dir, exist_ok=True)
        base_res = rollout_on_env(
            env, probe, library=lib_base, router=router, cfg=cfg,
            out_dir=base_dir, subset_gamefiles=probe_gfs,
            temperature=getattr(cfg, "gate_temperature", None))
        base_wins = sum(1 for r in base_res if r.get("hard"))


        cand_dir = os.path.join(epoch_dir, "ood_probe_cand")
        os.makedirs(cand_dir, exist_ok=True)
        cand_res = rollout_on_env(
            env, probe, library=lib_cand, router=router, cfg=cfg,
            out_dir=cand_dir, subset_gamefiles=probe_gfs,
            temperature=getattr(cfg, "gate_temperature", None))
        cand_wins = sum(1 for r in cand_res if r.get("hard"))
    finally:
        close_env(env)

    regressed = base_wins - cand_wins
    if getattr(cfg, "v11_coverage_first", False) and getattr(
            cfg, "v11_ood_veto", True):





        _b = {str(r.get("id")): bool(r.get("hard")) for r in base_res}
        _c = {str(r.get("id")): bool(r.get("hard")) for r in cand_res}
        regressed = sum(1 for it in probe
                        if _b.get(str(it.get("id")))
                        and not _c.get(str(it.get("id"))))
    ood_ok = regressed < cfg.ood_regression_threshold

    print(f"    [ood probe] base={base_wins}/{len(probe)} "
          f"cand={cand_wins}/{len(probe)} regressed={regressed} "
          f"→ {'OK' if ood_ok else 'REJECT (OOD regression)'}", flush=True)



    try:
        by_id_b = {str(r.get("id")): r for r in base_res}
        by_id_c = {str(r.get("id")): r for r in cand_res}
        per_task = [{
            "id": str(it.get("id")), "task_type": it.get("task_type", ""),
            "base_hard": int(bool(by_id_b.get(str(it.get("id")), {})
                                  .get("hard"))),
            "cand_hard": int(bool(by_id_c.get(str(it.get("id")), {})
                                  .get("hard"))),
        } for it in probe]
        with open(os.path.join(epoch_dir,
                               f"ood_probe_{family or 'cross'}.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"epoch": epoch, "family": family,
                       "base_wins": base_wins, "cand_wins": cand_wins,
                       "regressed": regressed, "ood_ok": ood_ok,
                       "per_task": per_task}, f, ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001 — observability never kills the probe
        pass

    return {"ood_ok": ood_ok, "base_wins": base_wins,
            "cand_wins": cand_wins, "regressed": regressed,
            "probe_tasks": probe_ids}


def _ood_v2_verdict(rows: dict, cfg) -> dict:
    """Implementation of ood v2 verdict."""
    base_total = sum(sum(r["old"]) for r in rows.values())
    cand_total = sum(sum(r["new"]) for r in rows.values())
    stable_reg = sorted(tid for tid, r in rows.items()
                        if all(x == 1 for x in r["old"])
                        and all(x == 0 for x in r["new"]))
    net_margin = float(cand_total - base_total)
    sreg_min = int(getattr(cfg, "v12_ood_stable_reg_min", 2))
    mveto = float(getattr(cfg, "v12_ood_margin_veto", -2.0))
    ood_ok = not (len(stable_reg) >= sreg_min or net_margin <= mveto)
    return {"ood_ok": ood_ok, "base_total": base_total,
            "cand_total": cand_total, "net_margin": net_margin,
            "stable_reg": stable_reg, "sreg_min": sreg_min,
            "margin_veto": mveto}


def _ood_probe_check_v2(lib_base, lib_cand, probe: list[dict], cfg,
                        router, epoch_dir: str, epoch: int,
                        family: str = "") -> dict:
    """Implementation of ood probe check v2."""
    if not probe:
        return {"ood_ok": True, "base_wins": 0, "cand_wins": 0,
                "regressed": 0, "probe_tasks": []}
    K = max(1, int(getattr(cfg, "v12_ood_probe_k", 3) or 3))
    temp = getattr(cfg, "gate_temperature", None)
    probe_ids = [str(it.get("id")) for it in probe]
    print(f"    [ood probe v2] {family or 'cross-family'}: {len(probe)} "
          f"tasks × K={K} paired trials", flush=True)


    base_trials = _v5_k_trials(lib_base, probe, K, temp,
                               os.path.join(epoch_dir, "ood_probe_base"),
                               None, cfg, router, None, "baseline")
    cand_trials = _v5_k_trials(lib_cand, probe, K, temp,
                               os.path.join(epoch_dir, "ood_probe_cand"),
                               None, cfg, router, None, "candidate")
    rows = _ratchet_rows(base_trials, cand_trials)
    vd = _ood_v2_verdict(rows, cfg)
    base_total = vd["base_total"]
    cand_total = vd["cand_total"]
    stable_reg = vd["stable_reg"]
    net_margin = vd["net_margin"]
    sreg_min = vd["sreg_min"]
    mveto = vd["margin_veto"]
    ood_ok = vd["ood_ok"]
    print(f"    [ood probe v2] base={base_total:g} cand={cand_total:g} "
          f"net_margin={net_margin:g} stable_reg={len(stable_reg)} "
          f"(veto: sreg>={sreg_min} or margin<={mveto:g}) → "
          f"{'OK' if ood_ok else 'REJECT (OOD regression)'}", flush=True)
    try:
        k = len(next(iter(rows.values()))["old"]) if rows else K
        per_task = [{"id": tid,
                     "base_avg": round(sum(r["old"]) / k, 4),
                     "cand_avg": round(sum(r["new"]) / k, 4),
                     "stable_reg": tid in set(stable_reg)}
                    for tid, r in rows.items()]
        with open(os.path.join(epoch_dir,
                               f"ood_probe_{family or 'cross'}.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"epoch": epoch, "family": family, "K": K,
                       "base_total": base_total, "cand_total": cand_total,
                       "net_margin": net_margin,
                       "stable_reg": stable_reg, "ood_ok": ood_ok,
                       "per_task": per_task}, f, ensure_ascii=False,
                      indent=2)
    except Exception:  # noqa: BLE001 — observability never kills the probe
        pass
    return {"ood_ok": ood_ok, "base_wins": base_total,
            "cand_wins": cand_total, "regressed": len(stable_reg),
            "net_margin": net_margin, "stable_reg_tasks": stable_reg,
            "probe_tasks": probe_ids}


def evaluate_family_ratchet(*, base_lib, cand_lib, items, cfg, router,
                            epoch_dir: str, tag: str, store=None, env=None,
                            ledger: dict | None = None, epoch: int = 0,
                            anchor_ids: set[str] | None = None,
                            K: int | None = None) -> dict:
    """Implementation of evaluate family ratchet."""
    K = K or max(1, int(getattr(cfg, "ratchet_trials_k", 3) or 3))
    temp = getattr(cfg, "gate_temperature", None)
    ledger = ledger if ledger is not None else {}

    missing = list(items)
    old_trials: list[list[dict]] = []
    if store is not None:
        valid, missing = store.valid_for_trials(base_lib, items, K)
        old_trials = [[valid[str(it["id"])][k_i] for it in items
                       if str(it["id"]) in valid] for k_i in range(K)]
    if missing:
        fresh = _v5_k_trials(base_lib, missing, K, temp,
                             os.path.join(epoch_dir, f"{tag}_base"),
                             env, cfg, router, ledger, "baseline")
        if old_trials and any(old_trials):
            old_trials = [old_trials[k_i] + fresh[k_i] for k_i in range(K)]
        else:
            old_trials = fresh
        if store is not None:
            store.record_trials(base_lib, fresh, epoch, tasks=missing)

    new_trials = _v5_k_trials(cand_lib, items, K, temp,
                              os.path.join(epoch_dir, f"{tag}_cand"),
                              env, cfg, router, ledger, "candidate")
    _v5_save_trials(epoch_dir, tag, old_trials, new_trials)
    rho = float(getattr(cfg, "rho_family", 1.0))
    v = _family_ratchet_verdict(old_trials, new_trials, items, rho,
                                anchor_ids=anchor_ids,
                                tau_floor=_v12_tau_floor(cfg))
    v["ledger"] = dict(ledger)
    return {"verdict": v, "old_trials": old_trials, "new_trials": new_trials}


def evaluate_shared_ratchet(*, base_lib, cand_lib, items, cfg, router,
                            epoch_dir: str, tag: str, store=None, env=None,
                            ledger: dict | None = None, epoch: int = 0,
                            K: int | None = None) -> dict:
    """Implementation of evaluate shared ratchet."""
    K = K or max(1, int(getattr(cfg, "ratchet_shared_k", 2) or 2))
    out = evaluate_family_ratchet(
        base_lib=base_lib, cand_lib=cand_lib, items=items, cfg=cfg,
        router=router, epoch_dir=epoch_dir, tag=tag, store=store, env=env,
        ledger=ledger, epoch=epoch, anchor_ids=None, K=K)
    rho = float(getattr(cfg, "rho_global", 2.0))
    v = _shared_ratchet_verdict(out["old_trials"], out["new_trials"],
                                items, rho, cfg=cfg,
                                incumbent_text=str(
                                    getattr(base_lib.shared, "content", "")
                                    or ""),
                                candidate_text=str(
                                    getattr(cand_lib.shared, "content", "")
                                    or ""))
    v["ledger"] = out["verdict"].get("ledger", {})
    return {"verdict": v, "old_trials": out["old_trials"],
            "new_trials": out["new_trials"]}
