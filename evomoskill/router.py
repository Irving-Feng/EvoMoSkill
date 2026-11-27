"""EvoMoSkill runtime utilities."""
from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager

from skillopt.model import chat_optimizer
from skillopt.utils import extract_json

from .library import SkillLibrary, tokenize
from .prompts import load_prompt

_TRANSFORM_GOAL_RE = re.compile(
    r"\b(?:put|move|place)\b\s+(?:a|an|the)?\s*"
    r"(cool|cooled|hot|heated|clean|cleaned)\b", re.IGNORECASE)
_ADJ_TO_FAMILY = {
    "cool": "pick_cool_then_place_in_recep",
    "cooled": "pick_cool_then_place_in_recep",
    "hot": "pick_heat_then_place_in_recep",
    "heated": "pick_heat_then_place_in_recep",
    "clean": "pick_clean_then_place_in_recep",
    "cleaned": "pick_clean_then_place_in_recep",
}
_TRANSFORM_FAMILIES = set(_ADJ_TO_FAMILY.values())

_CARD_SUFFIX_TRANSFORM = (" Tasks phrased as 'put a cool/hot/clean X ...' "
                          "REQUIRE the transformation first — this expert "
                          "handles them.")
_CARD_SUFFIX_PLACE = (" Only for goals with NO cool/hot/clean adjective "
                      "(those need the transformation experts).")


def _expert_family(library: SkillLibrary, rid: str) -> str:
    """Return the explicit expert family or infer it from supporting tasks."""
    r = library.by_id(rid)
    if r is not None and str(getattr(r, "family", "") or ""):
        return str(r.family)
    from .gate import _dominant_type_of
    try:
        return _dominant_type_of(library, rid) or ""
    except Exception:  # noqa: BLE001 — routing must never crash a rollout
        return ""


class Router:
    def __init__(self, cfg, *, read_only: bool = False):
        self.cfg = cfg
        self.read_only = bool(read_only)
        self._system = load_prompt("router_top1")

        self._jsonl_path: str | None = None
        self._jsonl_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._route_locks_guard = threading.Lock()
        self._route_locks: dict[tuple[int, str], list] = {}


        self.current_epoch: int = 0

    def set_jsonl(self, path: str | None) -> None:
        """Set the optional JSONL routing audit destination."""
        self._jsonl_path = path


    @contextmanager
    def _route_lock(self, library: SkillLibrary, key: str):
        lock_key = (id(library), key)
        with self._route_locks_guard:
            entry = self._route_locks.get(lock_key)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._route_locks[lock_key] = entry
            entry[1] += 1
            lock = entry[0]
        try:
            with lock:
                yield
        finally:
            with self._route_locks_guard:
                current = self._route_locks.get(lock_key)
                if current is entry:
                    current[1] -= 1
                    if current[1] == 0:
                        self._route_locks.pop(lock_key, None)

    def route_top1(self, goal: str, library: SkillLibrary, cfg=None,
                   *, log_entry: list[dict] | None = None,
                   task_type: str = "", task_id: str = "") -> str | None:
        cfg = cfg or self.cfg
        key = (goal or "").strip().lower() or task_id
        source = "none"


        min_confidence = float(
            getattr(cfg, "router_min_confidence", 0.0) or 0.0)
        # Goal-only cache entries do not retain confidence, so gated calls
        # must reroute rather than reuse an unqualified decision.
        use_cache = cfg.router_cache and min_confidence <= 0.0


        rid = self._transform_adjective_guard(goal, library, cfg)
        if rid is not None:
            source = "guard"
        elif use_cache:
            # Serialize only identical goals on the same library. The cached
            # sentinel "none" is a hit, not a reason to repeat an LLM call.
            with self._route_lock(library, key):
                if key in library.router_cache:
                    cached = library.router_cache[key]
                    rid = None if cached == "none" else cached
                    source = "cache"
                else:
                    rid, source = self._route(goal, library, cfg)
                    cacheable = source != "llm_error_fallback"
                    if rid is None:
                        vf = self._vacuum_fallback(goal, library, cfg)
                        if vf is not None:
                            rid, source = vf, "vacuum_fallback"
                    if cacheable and not self.read_only:
                        library.cache_route(key, rid)
        else:
            rid, source = self._route(goal, library, cfg)
            if rid is None:
                vf = self._vacuum_fallback(goal, library, cfg)
                if vf is not None:
                    rid, source = vf, "vacuum_fallback"
        if rid is not None and not any(r.id == rid for r in library.active):
            # Stale caches and assignments must never revive dormant experts.
            rid = None
            source = "invalid_route"
            if not self.read_only:
                with self._state_lock:
                    library.router_cache.pop(key, None)
        with self._state_lock:
            if rid and not self.read_only:
                r = library.by_id(rid)
                if r is not None:
                    r.routing_hits += 1
        entry = {
            "task_id": task_id, "goal": goal, "gt_task_type": task_type,
            "routed_id": rid, "source": source,
        }
        if log_entry is not None:
            log_entry.append(entry)
        if self._jsonl_path:
            try:
                line = json.dumps(entry, ensure_ascii=False)
                with self._jsonl_lock:
                    with open(self._jsonl_path, "a", encoding="utf-8") as f:
                        f.write(line + "\n")
            except Exception:  # noqa: BLE001 — observability never breaks routing
                pass

        if task_id and not self.read_only:
            with self._state_lock:
                library.record_assignment(
                    task_id, goal, task_type, rid,
                    epoch=(int(getattr(self, "current_epoch", 0))
                           if getattr(cfg, "v13_attr_family_field", False)
                           else cfg.seed),
                    conf=1.0)
        return rid

    def purge_guard_conflicts(self, library: SkillLibrary, cfg=None) -> int:
        """Drop cached routes that conflict with the transformation guard."""
        cfg = cfg or self.cfg
        if not getattr(cfg, "transform_adjective_guard", True):
            return 0
        purged = 0
        for key in list(library.router_cache.keys()):
            cached = library.router_cache.get(key)
            if not cached or cached == "none":
                continue
            g = self._transform_adjective_guard(key, library, cfg)
            if g is not None and g != cached:
                del library.router_cache[key]
                purged += 1
        return purged

    def _transform_adjective_guard(self, goal: str, library: SkillLibrary,
                                   cfg) -> str | None:
        """Route transformation phrasing to a matching active family expert."""
        if not getattr(cfg, "transform_adjective_guard", True):
            return None
        m = _TRANSFORM_GOAL_RE.search(goal or "")
        if not m:
            return None
        fam = _ADJ_TO_FAMILY[m.group(1).lower()]
        from .sampler import same_family
        for r in library.active:
            if same_family(_expert_family(library, r.id), fam):
                return r.id
        return None

    def route_many(self, tasks: list[dict], library: SkillLibrary,
                   workers: int = 32) -> list[str | None]:
        """Route independent tasks concurrently while preserving input order."""
        out: list[str | None] = [None] * len(tasks)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(self.route_top1, str(t.get("goal") or t.get("task_description") or ""),
                              library, self.cfg): i for i, t in enumerate(tasks)}
            for fut in as_completed(futs):
                out[futs[fut]] = fut.result()
        return out


    def _route(self, goal: str, library: SkillLibrary,
               cfg) -> tuple[str | None, str]:
        """Returns (routed_id, source)."""
        cards = library.route_cards()
        if not cards:
            return None, "none"
        mode = (cfg.router_mode or "llm").lower()
        if mode == "lexical":
            return self._lexical(goal, library), "lexical"
        if mode == "knn":
            return self._knn(goal, library), "knn"
        return self._llm(goal, cards, library, cfg)

    def _llm(self, goal: str, cards: list[dict],
             library: SkillLibrary | None, cfg=None) -> tuple[str | None, str]:
        """Route with the effective per-call configuration, falling back safely."""
        cfg = cfg or self.cfg
        lines = []
        from .sampler import same_family
        for c in cards:
            card = str(c["route_card"])
            if library is not None:
                fam = _expert_family(library, c["id"])
                if fam and any(same_family(fam, tf)
                               for tf in _TRANSFORM_FAMILIES):
                    card += _CARD_SUFFIX_TRANSFORM
                elif fam and same_family(fam, "pick_and_place"):
                    card += _CARD_SUFFIX_PLACE
            lines.append(f"- id={c['id']}: {card}")
        cards_block = "\n".join(lines)
        user = (f"## Task Goal\n{goal or '(empty goal)'}\n\n"
                f"## Route Cards\n{cards_block}\n\n"
                f"Pick the single best routed_id (or 'none').")
        min_conf = float(getattr(cfg, "router_min_confidence", 0.0) or 0.0)
        allow_abstain = bool(getattr(cfg, "router_allow_abstain", False))
        if min_conf > 0.0:
            user += ('\n\nAnswer JSON as {"routed_id": "...", "confidence": '
                     "0.0-1.0}. Use 'none' with high confidence when no card "
                     "clearly applies — an unrouted task is handled by the "
                     "general shared guidance, which is better than a wrong "
                     "expert.")
        elif allow_abstain:
            user += ("\n\nUse 'none' when no card clearly applies — an "
                     "unrouted task is handled by the general shared "
                     "guidance, which is better than a wrong expert.")
        try:
            import os as _os
            _rt = _os.environ.get("EVOMOSKILL_ROUTER_TIMEOUT") or ""
            resp, _ = chat_optimizer(system=self._system, user=user,
                                     max_completion_tokens=1024, retries=3,
                                     stage="router",
                                     timeout=(float(_rt) if _rt else None),
                                     temperature=getattr(cfg,
                                                         "router_temperature",
                                                         None))
            data = extract_json(resp)
            if data:
                rid = str(data.get("routed_id", "none"))
                if rid and rid != "none":
                    if min_conf > 0.0:
                        try:
                            conf = float(data.get("confidence", 1.0))
                        except (TypeError, ValueError):
                            conf = 1.0
                        if conf < min_conf:
                            return None, "llm_abstain"
                    if library is not None and any(
                            r.id == rid for r in library.active):
                        return rid, "llm"
                    return self._lexical(goal, library), "llm_error_fallback"

                if allow_abstain and (not rid or rid == "none"):
                    return None, "llm_none"
        except Exception:
            return self._lexical(goal, library), "llm_error_fallback"
        return self._lexical(goal, library), "lexical"


    def _lexical(self, goal: str, library: SkillLibrary | None) -> str | None:
        if library is None:
            return None
        toks = tokenize(goal)
        if not toks:
            return None


        adj_fam = ""
        m = _TRANSFORM_GOAL_RE.search(goal or "")
        if m:
            adj_fam = _ADJ_TO_FAMILY[m.group(1).lower()]
        from .sampler import same_family
        best, best_score = None, 0
        for r in library.active:
            sig = r.signature_keywords or []
            if not sig:
                score = 0
            else:
                score = sum(1 for kw in sig if all(t in toks for t in kw.split()))
            if adj_fam and same_family(_expert_family(library, r.id), adj_fam):
                score += 1
            if score > best_score:
                best_score, best = score, r.id
        return best if best_score > 0 else None



    _VACUUM_GOAL_FAM = (
        (re.compile(r"\bcool", re.IGNORECASE), "pick_cool_then_place_in_recep"),
        (re.compile(r"\bheat|\bhot\b", re.IGNORECASE), "pick_heat_then_place_in_recep"),
        (re.compile(r"\bclean|\bwash", re.IGNORECASE), "pick_clean_then_place_in_recep"),
        (re.compile(r"\btwo\b", re.IGNORECASE), "pick_two_obj_and_place"),
        (re.compile(r"\blook at\b|\bexamine\b|\bdesklamp\b", re.IGNORECASE),
         "look_at_obj_in_light"),
    )

    def _vacuum_fallback(self, goal: str, library: SkillLibrary,
                         cfg) -> str | None:
        """Expert-less family → the best measured surrogate expert
        (lib.meta['vacuum_fallback'][family], maintained by the trainer from
        training-side win rates). Never fires for a family that HAS an
        active expert (normal routing owns those)."""
        if not getattr(cfg, "vacuum_fallback", True):
            return None
        vf = (getattr(library, "meta", None) or {}).get("vacuum_fallback") or {}
        if not vf:
            return None
        from .sampler import same_family
        g = (goal or "").lower()
        for rx, fam in self._VACUUM_GOAL_FAM:
            if not rx.search(g):
                continue

            has_expert = any(
                same_family(_expert_family(library, r.id), fam)
                for r in library.active)
            if has_expert:
                return None
            rid = vf.get(fam)
            r = library.by_id(rid) if rid else None
            if r is not None and r.status == "active":
                return rid
            return None
        return None


    def _knn(self, goal: str, library: SkillLibrary, k: int = 5) -> str | None:
        toks = tokenize(goal)
        with self._state_lock:
            assignments = [dict(assignment) for assignment in library.assignments]
        if not toks or not assignments:
            return None
        scored = []
        for a in assignments:
            if not a.get("routed_id"):
                continue
            at = tokenize(a.get("task_desc") or "")
            if not at:
                continue
            j = len(toks & at) / max(1, len(toks | at))
            scored.append((j, a["routed_id"]))
        if not scored:
            return None
        scored.sort(reverse=True)
        from collections import Counter
        top = [rid for _, rid in scored[:k]]
        c = Counter(top)
        rid, _ = c.most_common(1)[0]
        return rid


def generate_route_card(content: str, support_descs: list[str]) -> dict:
    """Ask the teacher for a route_card + signature_keywords for a body.

    Used as a lightweight refresh when an expert's content changed but we did
    not go through the full teach path (e.g. after merge/split body edits).
    """
    system = load_prompt("teach_rewrite")
    sup = "\n".join(f"- {d}" for d in support_descs[:6]) or "(none)"
    user = (f"## Channel\nkind=routed (route-card refresh)\n\n"
            f"## Current Content\n{content[:4000]}\n\n"
            f"## Support task descriptions\n{sup}\n\n"
            f"Produce a route_card + signature_keywords ONLY (reuse the body).")
    try:
        resp, _ = chat_optimizer(system=system, user=user,
                                 max_completion_tokens=2048, retries=3,
                                 stage="route_card")
        data = extract_json(resp)
        if data:
            return {
                "route_card": str(data.get("route_card", "")).strip(),
                "signature_keywords": [str(x).lower() for x in data.get("signature_keywords", [])],
            }
    except Exception:
        pass
    return {"route_card": "", "signature_keywords": []}


def card_content_check(card: str, content: str) -> str:
    """Card content check."""
    card = str(card or "").strip()
    if not card or not str(content or "").strip():
        return card
    system = ("You audit a skill's route card against its body. A route card "
              "must claim ONLY what the body actually teaches — nothing more.")
    user = (f"## Route card (advertised scope)\n{card}\n\n"
            f"## Skill body (actual content)\n{str(content)[:4000]}\n\n"
            "If the card claims capabilities the body does not teach, rewrite "
            "the card to cover ONLY what the body teaches (same style, ≤2 "
            "sentences). If the card is already accurate, return it "
            "unchanged.\n"
            'Return JSON: {"route_card": "..."}')
    try:
        resp, _ = chat_optimizer(system=system, user=user,
                                 max_completion_tokens=1024, retries=2,
                                 stage="card_content_check")
        data = extract_json(resp)
        narrowed = str((data or {}).get("route_card") or "").strip()
        return narrowed or card
    except Exception:
        return card
