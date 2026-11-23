"""EvoMoSkill library state — Shared + adaptive Routed + route cards + lineage.

Implements §3 (library structure), §7.1 (empty init), §8 (lineage / retire),
§9 (adaptive K). All artifacts are persisted to disk for resume.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from typing import Any


def _safe_id(prefix: str, n: int) -> str:
    return f"{prefix}{n:03d}"


def fsync_directory(path: str) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write_text(path: str, text: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.",
                               suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
        fsync_directory(directory)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def atomic_write_json(path: str, payload: Any) -> None:
    """Atomically publish deterministic, human-readable JSON."""
    _atomic_write_text(path, json.dumps(
        payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


@dataclass
class Evidence:
    """Provenance for a piece of a skill (§3 'supporting training evidence')."""
    epoch: int
    source_task_ids: list[str]
    lesson_texts: list[str]
    gate_delta: float = 0.0
    operator: str = "birth"
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Evidence":
        return Evidence(**d)


@dataclass
class RoutedSkill:
    id: str
    content: str
    route_card: str
    signature_keywords: list[str] = field(default_factory=list)
    support_task_ids: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    version: int = 1
    status: str = "active"
    born_epoch: int = 0
    lineage: list[dict] = field(default_factory=list)
    last_epoch: int = 0
    routing_hits: int = 0
    gate_accepts: int = 0
    gate_rejects: int = 0
    family: str = ""



    teaches_since_real_gain: int = 0



    ab_verified: bool = False




    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "RoutedSkill":
        return RoutedSkill(**d)

    def add_evidence(self, ev: Evidence) -> None:
        self.evidence.append(ev.to_dict())
        self.version += 1
        self.last_epoch = ev.epoch

    def record_lineage(self, op: str, epoch: int, **extra) -> None:
        self.lineage.append({"op": op, "epoch": epoch, "ts": time.time(), **extra})


@dataclass
class SharedSkill:
    content: str = ""
    version: int = 0
    evidence: list[dict] = field(default_factory=list)
    lineage: list[dict] = field(default_factory=list)
    last_epoch: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "SharedSkill":
        return SharedSkill(**d)

    def add_evidence(self, ev: Evidence) -> None:
        self.evidence.append(ev.to_dict())
        self.version += 1
        self.last_epoch = ev.epoch

    def record_lineage(self, op: str, epoch: int, **extra) -> None:
        self.lineage.append({"op": op, "epoch": epoch, "ts": time.time(), **extra})


class SkillLibrary:
    """Persistent skill bank: 1 Shared + N active Routed + dormant pool + router data.

    On-disk layout (under ``out_root``)::

        library.json            index (everything except large bodies)
        shared.md               Shared body
        routed/<id>.md          each Routed body
        routed/<id>.meta.json   per-expert metadata/lineage/evidence
        route_cards.json        compact router index
        assignments.jsonl       accepted task→channel assignments (append-only)
        router_cache.json       task_desc -> routed_id cache
    """

    def __init__(self, out_root: str, kmax: int, m_birth: int = 4, m_gate: int = 4):
        self.out_root = out_root
        self.kmax = kmax
        self.m_birth = m_birth
        self.m_gate = m_gate
        self.shared = SharedSkill()
        self.routed: list[RoutedSkill] = []
        self.dormant: list[RoutedSkill] = []
        self.assignments: list[dict] = []
        self.router_cache: dict[str, str] = {}
        self.meta: dict[str, Any] = {"epochs_completed": 0, "next_id": 1, "created": time.time()}




        self.detox_on_inject: bool = True






        self.precedents: dict[str, list[dict]] = {}
        self._routed_dir = os.path.join(out_root, "routed")




    @property
    def active(self) -> list[RoutedSkill]:
        return [r for r in self.routed if r.status == "active"]

    @property
    def K(self) -> int:
        return len(self.active)

    def by_id(self, rid: str) -> RoutedSkill | None:
        for r in self.routed:
            if r.id == rid:
                return r
        for r in self.dormant:
            if r.id == rid:
                return r
        return None

    def next_id(self) -> str:
        nid = _safe_id("r", self.meta["next_id"])
        self.meta["next_id"] += 1
        return nid

    def capacity_available(self) -> bool:
        return self.K < self.kmax


    def shared_tokens(self) -> int:
        return _approx_tokens(self.shared.content)

    def routed_tokens(self, rid: str | None) -> int:
        if not rid:
            return 0
        r = self.by_id(rid)
        return _approx_tokens(r.content) if r else 0

    def avg_routed_tokens(self) -> float:
        active = self.active
        if not active:
            return 0.0
        return sum(_approx_tokens(r.content) for r in active) / len(active)

    def cost(self, routed_id_counts: dict[str, int] | None = None) -> float:
        """C(L,g) = |shared| + avg|s_g(x)| + kappa*K  (κ applied by caller)."""
        s = self.shared_tokens()
        a = self.avg_routed_tokens()
        return s + a

    def route_cards(self) -> list[dict]:
        return [{"id": r.id, "route_card": r.route_card,
                 "signature": r.signature_keywords,
                 "support_count": len(r.support_task_ids)}
                for r in self.active]


    def add_routed(self, sk: RoutedSkill) -> None:
        self.routed.append(sk)
        self.router_cache.clear()
        self._write_routed_body(sk)

    def replace_routed_content(self, rid: str, content: str, route_card: str,
                               signature: list[str], ev: Evidence) -> None:
        r = self.by_id(rid)
        if r is None:
            raise KeyError(rid)
        r.content = content
        r.route_card = route_card
        r.signature_keywords = signature
        self.router_cache.clear()
        r.add_evidence(ev)
        r.record_lineage("rewrite", ev.epoch, gate_delta=ev.gate_delta)
        self._write_routed_body(r)

    def set_shared(self, content: str, ev: Evidence) -> None:
        self.shared.content = content
        self.shared.add_evidence(ev)
        self.shared.record_lineage("rewrite", ev.epoch, gate_delta=ev.gate_delta)
        self._write_shared_body()

    def promote_to_shared(self, rid: str, content: str, ev: Evidence) -> None:
        """Move a piece of a routed expert into Shared (§8.5)."""
        self.shared.content = content
        self.shared.add_evidence(ev)
        self.shared.record_lineage("promote", ev.epoch, from_routed=rid)
        r = self.by_id(rid)
        if r is not None:
            r.record_lineage("promoted_from", ev.epoch)
        self._write_shared_body()

    def demote_from_shared(self, rid: str, content: str, ev: Evidence) -> None:
        """Move a Shared piece back into a (new or existing) routed expert (§8.5)."""
        if rid in {r.id for r in self.routed}:
            self.replace_routed_content(rid, content, ev.route_card if hasattr(ev, "route_card") else "",
                                        [], ev)
        else:
            sk = RoutedSkill(id=rid, content=content, route_card=ev.note or "demoted from shared",
                             born_epoch=ev.epoch, version=1)
            sk.add_evidence(ev)
            sk.record_lineage("demote", ev.epoch, from_shared=True)
            self.add_routed(sk)
        self.shared.record_lineage("demote", ev.epoch, to_routed=rid)

    def retire(self, rid: str, epoch: int, reason: str) -> None:
        r = self.by_id(rid)
        if r is None or r.status != "active":
            return
        r.status = "dormant"
        self.router_cache.clear()
        r.record_lineage("retire", epoch, reason=reason)
        self.dormant.append(r)
        self.routed = [x for x in self.routed if x.id != rid]

    def revive(self, rid: str, epoch: int) -> bool:
        for i, r in enumerate(self.dormant):
            if r.id == rid:
                r.status = "active"
                self.router_cache.clear()
                r.record_lineage("revive", epoch)
                self.routed.append(r)
                self.dormant.pop(i)
                return True
        return False

    def merge(self, id_a: str, id_b: str, new_id: str, content: str, route_card: str,
              signature: list[str], ev: Evidence) -> RoutedSkill:
        """Implementation of merge."""
        a = self.by_id(id_a)
        b = self.by_id(id_b)
        sk = RoutedSkill(
            id=new_id, content=content, route_card=route_card, signature_keywords=signature,
            support_task_ids=list(dict.fromkeys((a.support_task_ids if a else []) +
                                                 (b.support_task_ids if b else []))),
            born_epoch=ev.epoch, version=1,
        )
        sk.add_evidence(ev)
        sk.record_lineage("merge", ev.epoch, from_ids=[id_a, id_b])
        self.add_routed(sk)

        self.retire(id_a, ev.epoch, f"merged into {new_id}")
        self.retire(id_b, ev.epoch, f"merged into {new_id}")
        return sk

    def merge_into(self, keep_id: str, drop_id: str, content: str, ev: Evidence,
                   route_card: str | None = None,
                   signature: list[str] | None = None) -> RoutedSkill:
        """Merge into."""
        keep = self.by_id(keep_id)
        drop = self.by_id(drop_id)
        if keep is None or drop is None:
            raise KeyError(f"merge_into: missing {keep_id if keep is None else drop_id}")
        self.replace_routed_content(
            keep_id, content,
            keep.route_card if route_card is None else route_card,
            keep.signature_keywords if signature is None else signature,
            ev)
        keep = self.by_id(keep_id)
        for tid in drop.support_task_ids:
            if tid not in keep.support_task_ids:
                keep.support_task_ids.append(tid)
        keep.record_lineage("merge", ev.epoch, from_ids=[keep_id, drop_id],
                            survivor=True, absorbed=drop_id)
        self.retire(drop_id, ev.epoch, f"merged into {keep_id} (absorbed)")
        return keep

    def split(self, src_id: str, new_id: str, content_a: str, content_b: str,
              route_card_a: str, route_card_b: str, sig_a: list[str], sig_b: list[str],
              ev: Evidence) -> tuple[RoutedSkill, RoutedSkill]:
        """Implementation of split."""
        src = self.by_id(src_id)
        if src is None:
            raise KeyError(src_id)
        a = src
        a.content = content_a
        a.route_card = route_card_a
        a.signature_keywords = sig_a
        a.add_evidence(Evidence(epoch=ev.epoch, source_task_ids=[], lesson_texts=[],
                                gate_delta=ev.gate_delta, operator="split"))
        a.record_lineage("split", ev.epoch, from_id=src_id, role="A")
        b = RoutedSkill(id=new_id, content=content_b, route_card=route_card_b,
                        signature_keywords=sig_b, born_epoch=ev.epoch, version=1)
        b.add_evidence(Evidence(epoch=ev.epoch, source_task_ids=[], lesson_texts=[],
                                gate_delta=ev.gate_delta, operator="split"))
        b.record_lineage("split", ev.epoch, from_id=src_id, role="B")
        self.routed.append(b)
        self.router_cache.clear()
        self._write_routed_body(a)
        self._write_routed_body(b)
        return a, b


    def record_assignment(self, task_id: str, task_desc: str, task_type: str,
                          routed_id: str | None, epoch: int, conf: float = 1.0) -> None:
        rec = {"task_id": task_id, "task_desc": task_desc, "task_type": task_type,
               "routed_id": routed_id, "epoch": epoch, "conf": conf}
        self.assignments.append(rec)
        self.assignments.sort(key=lambda item: (
            int(item.get("epoch", 0) or 0), str(item.get("task_id") or ""),
            str(item.get("routed_id") or ""), str(item.get("task_desc") or "")))
        if getattr(self, "router_mode", "") == "knn":
            self.router_cache.clear()

        if routed_id:
            r = self.by_id(routed_id)
            if r is not None and task_id not in r.support_task_ids:
                r.support_task_ids.append(task_id)
                r.support_task_ids.sort()

    def cache_route(self, task_desc_key: str, routed_id: str | None) -> None:
        self.router_cache[task_desc_key] = routed_id or "none"

    def lookup_cached_route(self, task_desc_key: str) -> str | None:
        v = self.router_cache.get(task_desc_key)
        if v is None:
            return None
        return None if v == "none" else v


    def _write_shared_body(self) -> None:
        _atomic_write_text(os.path.join(self.out_root, "shared.md"),
                           self.shared.content)

    def _write_routed_body(self, sk: RoutedSkill) -> None:
        _atomic_write_text(os.path.join(self._routed_dir, f"{sk.id}.md"),
                           sk.content)
        atomic_write_json(os.path.join(self._routed_dir, f"{sk.id}.meta.json"),
                          sk.to_dict())

    def save(self) -> None:
        os.makedirs(self.out_root, exist_ok=True)
        self._write_shared_body()
        for r in list(self.routed) + list(self.dormant):
            self._write_routed_body(r)

        # The index embeds every piece of state needed to reconstruct the
        # library. Publishing it is the sole consistency commit point; the
        # sidecar files below are compatibility/inspection exports only.
        index = {
            "storage_version": 2,
            "kmax": self.kmax, "m_birth": self.m_birth, "m_gate": self.m_gate,
            "shared": self.shared.to_dict(),
            "routed": [r.to_dict() for r in self.routed],
            "dormant": [r.to_dict() for r in self.dormant],
            "meta": self.meta,
            "assignments": self.assignments,
            "router_cache": self.router_cache,
            "precedents": self.precedents,
        }
        atomic_write_json(os.path.join(self.out_root, "library.json"), index)

        # Compatibility exports are always derived from the committed index
        # state, never exposed ahead of that commit point.
        atomic_write_json(os.path.join(self.out_root, "route_cards.json"),
                          self.route_cards())
        assignment_text = "".join(
            json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n"
            for rec in self.assignments)
        _atomic_write_text(os.path.join(self.out_root, "assignments.jsonl"),
                           assignment_text)
        atomic_write_json(os.path.join(self.out_root, "router_cache.json"),
                          self.router_cache)
        atomic_write_json(os.path.join(self.out_root, "precedents.json"),
                          self.precedents)

    @classmethod
    def load_or_init(cls, out_root: str, kmax: int, m_birth: int = 4,
                     m_gate: int = 4) -> "SkillLibrary":
        lib = cls(out_root, kmax, m_birth, m_gate)
        idx = os.path.join(out_root, "library.json")
        if not os.path.exists(idx):
            orphaned = ("shared.md", "routed", "assignments.jsonl",
                        "router_cache.json", "library_lastepoch.json")
            if any(os.path.exists(os.path.join(out_root, name)) for name in orphaned):
                raise FileNotFoundError(
                    f"skill library index is missing from non-empty library directory: {idx}")
            return lib
        with open(idx, encoding="utf-8") as f:
            d = json.load(f)
        lib.kmax = d.get("kmax", kmax)
        lib.m_birth = d.get("m_birth", m_birth)
        lib.m_gate = d.get("m_gate", m_gate)
        lib.shared = SharedSkill.from_dict(d.get("shared", {}))
        lib.routed = [RoutedSkill.from_dict(r) for r in d.get("routed", [])]
        lib.dormant = [RoutedSkill.from_dict(r) for r in d.get("dormant", [])]
        lib.meta = d.get("meta", lib.meta)
        if d.get("storage_version", 0) >= 2:
            lib.assignments = list(d.get("assignments", []))
            lib.router_cache = dict(d.get("router_cache", {}))
            lib.precedents = {
                str(family): list(cards)
                for family, cards in d.get("precedents", {}).items()}
            return lib
        ap = os.path.join(out_root, "assignments.jsonl")
        if os.path.exists(ap):
            with open(ap, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            lib.assignments.append(json.loads(line))
                        except Exception:
                            pass
        cp = os.path.join(out_root, "router_cache.json")
        if os.path.exists(cp):
            with open(cp, encoding="utf-8") as f:
                lib.router_cache = json.load(f)
        pp = os.path.join(out_root, "precedents.json")
        if os.path.exists(pp):
            try:
                with open(pp, encoding="utf-8") as f:
                    lib.precedents = json.load(f)
            except Exception:  # noqa: BLE001 — corrupt precedents degrade
                lib.precedents = {}
        return lib


    def context_for(self, routed_id: str | None) -> str:
        """Implementation of context for."""
        parts = []
        if self.shared.content.strip():
            parts.append(self.shared.content.strip())
        if routed_id:
            r = self.by_id(routed_id)
            if r and r.content.strip():
                parts.append(r.content.strip())
        text = "\n\n".join(parts)
        if getattr(self, "detox_on_inject", True):
            from .teacher import detox_skill_body, has_format_markers
            if has_format_markers(text):
                text, _n = detox_skill_body(text)
        return text

    def context_for_qa(self, family: str | None) -> str:
        """Implementation of context for qa."""
        from .teacher import extract_family_section, remove_family_section
        body = self.shared.content or ""
        base = body
        for m in re.finditer(r"<!-- FAMILY_SECTION (\S+) -->", body):
            base = remove_family_section(base, m.group(1))
        parts = []
        if base.strip():
            parts.append(base.strip())
        sec = extract_family_section(body, str(family or ""))
        if sec:
            parts.append(f"## Answer-type notes ({family})\n{sec}")
        text = "\n\n".join(parts)
        if getattr(self, "detox_on_inject", True):
            from .teacher import detox_skill_body, has_format_markers
            if has_format_markers(text):
                text, _n = detox_skill_body(text)
        return text

    def context_for_qa_v5(self, routed_id: str | None,
                          family: str | None) -> str:
        """Implementation of context for qa v5."""
        from .teacher import extract_family_section, remove_family_section
        body = self.shared.content or ""
        base = body
        for m in re.finditer(r"<!-- FAMILY_SECTION (\S+) -->", body):
            base = remove_family_section(base, m.group(1))
        parts = []
        if base.strip():
            parts.append(base.strip())
        fam = str(family or "")
        if fam:
            sec = extract_family_section(body, fam)
            if sec:
                parts.append(f"## Answer-type notes ({fam})\n{sec.strip()}")
        if routed_id:
            r = self.by_id(routed_id)
            if r and r.content.strip():
                parts.append(r.content.strip())
        cards = (self.precedents or {}).get(fam) or []
        if cards:
            from .precedents import render_precedent_block
            parts.append(render_precedent_block(fam, cards))
        text = "\n\n".join(parts)
        if getattr(self, "detox_on_inject", True):
            from .teacher import detox_skill_body, has_format_markers
            if has_format_markers(text):
                text, _n = detox_skill_body(text)
        return text

    def snapshot_summary(self) -> dict:
        return {
            "K_active": self.K, "K_dormant": len(self.dormant), "kmax": self.kmax,
            "shared_tokens": self.shared_tokens(),
            "avg_routed_tokens": round(self.avg_routed_tokens(), 1),
            "routed": [{"id": r.id, "card": r.route_card, "support": len(r.support_task_ids),
                        "hits": r.routing_hits, "v": r.version, "status": r.status}
                       for r in self.routed + self.dormant],
        }


    def eval_clone(self, *, shared_override: str | None = None,
                   routed_overrides: dict[str, dict] | None = None,
                   add_routed: list[dict] | None = None) -> "SkillLibrary":
        """Return an isolated copy used only for gate rollouts.

        ``routed_overrides``: {id: {content, route_card, signature_keywords}}.
        ``add_routed``: list of {id, content, route_card, signature_keywords} new
        experts to inject (so the router can route to them during the gate).
        The clone shares NO mutable state with this library's persistent fields.
        """
        import copy
        clone = SkillLibrary(self.out_root, self.kmax, self.m_birth, self.m_gate)
        clone.shared = SharedSkill(
            content=(self.shared.content if shared_override is None else shared_override),
            version=self.shared.version, evidence=list(self.shared.evidence),
            lineage=list(self.shared.lineage), last_epoch=self.shared.last_epoch,
        )
        overrides = routed_overrides or {}
        clone.routed = []
        for r in self.routed:
            if r.id in overrides:
                o = overrides[r.id]
                cr = RoutedSkill(
                    id=r.id, content=o.get("content", r.content),
                    route_card=o.get("route_card", r.route_card),
                    signature_keywords=o.get("signature_keywords", r.signature_keywords),
                    support_task_ids=list(r.support_task_ids), evidence=list(r.evidence),
                    version=r.version, status="active", born_epoch=r.born_epoch,
                    lineage=list(r.lineage), last_epoch=r.last_epoch,
                    routing_hits=r.routing_hits, gate_accepts=r.gate_accepts,
                    gate_rejects=r.gate_rejects,
                    family=str(getattr(r, "family", "") or ""))
            else:
                cr = copy.deepcopy(r)
            clone.routed.append(cr)
        clone.dormant = [copy.deepcopy(r) for r in self.dormant]
        for nr in (add_routed or []):
            sk = RoutedSkill(
                id=nr["id"], content=nr["content"], route_card=nr.get("route_card", ""),
                signature_keywords=nr.get("signature_keywords", []),
                support_task_ids=list(nr.get("support_task_ids", [])),
                born_epoch=nr.get("born_epoch", 0), version=1, status="active",
                family=str(nr.get("family") or ""))
            clone.routed.append(sk)
        clone.assignments = list(self.assignments)
        clone.router_cache = ({} if routed_overrides or add_routed
                              else dict(self.router_cache))
        clone.meta = dict(self.meta)
        clone.detox_on_inject = getattr(self, "detox_on_inject", True)
        clone.runtime_signature = getattr(self, "runtime_signature", "")
        clone.sb_data_root = getattr(self, "sb_data_root", "")
        clone.router_mode = getattr(self, "router_mode", "")



        clone.precedents = {k: [dict(c) for c in v]
                            for k, v in (self.precedents or {}).items()}
        return clone

    def full_clone(self) -> "SkillLibrary":
        return self.eval_clone()


def _approx_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token)."""
    return max(1, len(text) // 4)







PROTECTED_MARKERS = {
    "shared": ("<!-- SLOW_UPDATE_START -->", "<!-- SLOW_UPDATE_END -->"),
    "routed": ("<!-- CORE_RULES_START -->", "<!-- CORE_RULES_END -->"),
}


def _markers(kind: str) -> tuple[str, str]:
    return PROTECTED_MARKERS.get(kind, PROTECTED_MARKERS["routed"])


def has_protected_field(body: str, kind: str) -> bool:
    start, end = _markers(kind)
    return start in (body or "") and end in (body or "")


def _block_span(body: str, kind: str) -> tuple[int, int] | None:
    """(start, end_exclusive) of the full START…END block incl. markers; None if
    the markers are absent or malformed (orphan start → nothing to protect)."""
    start, end = _markers(kind)
    s = (body or "").find(start)
    if s < 0:
        return None
    e = body.find(end, s)
    if e < 0:
        return None
    return s, e + len(end)


def extract_protected_field(body: str, kind: str) -> str:
    """Inner content of the protected block (between the markers), stripped."""
    span = _block_span(body, kind)
    if span is None:
        return ""
    start, _end = _markers(kind)
    return body[span[0] + len(start):span[1] - len(_markers(kind)[1])].strip()


def _strip_all_protected_fields(body: str, kind: str) -> str:
    """Remove every marker pair (and content between) of this kind."""
    start, end = _markers(kind)
    while True:
        s = body.find(start)
        if s < 0:
            break
        e = body.find(end, s)
        if e < 0:
            body = body[:s] + body[s + len(start):]
            break
        body = body[:s] + body[e + len(end):]
    body = body.replace(end, "")
    while "\n\n\n" in body:
        body = body.replace("\n\n\n", "\n\n")
    return body.rstrip()


def replace_protected_field(body: str, kind: str, new_content: str) -> str:
    """Replace protected field."""
    start, end = _markers(kind)
    body = _strip_all_protected_fields(body or "", kind)
    block = f"\n\n{start}\n{(new_content or '').strip()}\n{end}\n"
    return body + block


def enforce_protected_block(old_body: str, new_body: str, kind: str) -> tuple[str, bool]:
    """Implementation of enforce protected block."""
    span = _block_span(old_body or "", kind)
    if span is None:
        return new_body, False
    old_block = old_body[span[0]:span[1]]
    new_span = _block_span(new_body or "", kind)
    if new_span is not None:
        fixed = new_body[:new_span[0]] + old_block + new_body[new_span[1]:]
        return fixed, (fixed != new_body)
    fixed = (new_body or "").rstrip() + "\n\n" + old_block + "\n"
    return fixed, True


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))
