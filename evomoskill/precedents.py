"""EvoMoSkill runtime utilities."""
from __future__ import annotations

import re

_TYPE_LABEL = {
    "F1": "two legal forms — pick the one the grader expects",
    "F2": "right sentence, right TYPE of entity — do not grab the neighbor",
    "F3": "surface form — match the exact spelling the context supports",
    "F4": "coreference — resolve what this/one/these points to FIRST, then pick its span, not the rival named beside it",
    "F5": "form convention — the right fact in the wrong SHAPE still fails exact match; copy the gold's granularity",
}


def f5_form_ores(failures: list[dict], *, family: str) -> list[dict]:
    """F5 form ores."""
    ores: list[dict] = []
    for f in failures or []:
        item = f.get("item") or {}
        golds = [str(a) for a in (item.get("answers") or []) if str(a).strip()]
        pred = str(f.get("pred") or "").strip()
        if not golds or not pred:
            continue
        gold = golds[0]
        evs = _sentences_with(str(item.get("context") or ""), gold)
        if not evs:
            continue
        ores.append({
            "mine_type": "F5",
            "train_id": str(item.get("id") or ""),
            "family": family,
            "question": str(item.get("question")
                            or item.get("task_description") or ""),
            "evidence": evs[0][:400],
            "candidates": [pred, gold],
            "gold": gold,
        })
    return ores


def render_precedent_block(family: str, cards: list[dict]) -> str:
    """Render one family's cards as the injectable worked-example section."""
    lines = [f"## Worked examples for {family} questions",
             "These show HOW the correct span was chosen on practice "
             "questions. Follow the same decision procedure on the new "
             "question. The slot:/picked: lines mirror the required output "
             "procedure.", ""]
    for i, c in enumerate(cards, 1):
        lines.append(f"### Example {i} ({_TYPE_LABEL.get(c.get('mine_type'), 'worked example')})")
        lines.append(f"Q: {c.get('q', '')}")
        lines.append(f"Evidence: \"{c.get('evidence', '')}\"")
        if c.get("slot"):
            lines.append(f"slot: {c['slot']}")
        cands = c.get("candidates") or []
        if len(cands) >= 2:
            lines.append(f"candidates: {cands[0]}  |  {cands[1]}")
        lines.append(f"picked: {c.get('picked', '')}")
        lines.append(f"why: {c.get('why', '')}")
        lines.append("")
    return "\n".join(lines).rstrip()




_WORD_DIGIT = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen",
    "14": "fourteen", "15": "fifteen", "20": "twenty", "30": "thirty",
    "40": "forty", "50": "fifty", "60": "sixty", "70": "seventy",
    "80": "eighty", "90": "ninety", "100": "hundred", "1000": "thousand",
}

_CAP_SPAN = re.compile(r"\b(?:[A-Z][\w'&.\-]*(?:\s+(?:of|the|de|van|von|der|da|di|le|la)\s+|\s+|\b)){1,5}[A-Z][\w'&.\-]*")
_NAME_LIKE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _sentences_with(context: str, needle: str) -> list[str]:
    """Sentences/fragments of context containing needle (case-insensitive)."""
    if not needle:
        return []
    out = []


    frags = re.split(r"(?:\[DOC\]|\[TLE\]|(?<=[.!?])\s+)", context or "")
    nlow = needle.lower()
    for fr in frags:
        fr = fr.strip()
        if fr and nlow in fr.lower():
            out.append(fr)
    return out


def _f1_ore(gold: str, context: str) -> tuple[list[str], str] | None:
    """Form conflict: context carries both gold and a longer/shorter legal
    form of the same entity. Returns (candidates, evidence)."""
    g = gold.strip()
    if len(g) < 4:
        return None
    evs = _sentences_with(context, g)
    if not evs:
        return None
    glow = g.lower()
    best_long = None
    for m in _CAP_SPAN.finditer(context):
        span = m.group(0).strip()
        slow = span.lower()
        if glow in slow and slow != glow and len(span) > len(g) + 2:
            if best_long is None or len(span) < len(best_long):
                best_long = span
    if best_long:
        return [g, best_long], evs[0][:300]

    toks = g.split()
    if len(toks) >= 2:
        last = toks[-1]
        if len(last) >= 4:


            standalone = False
            for mm in re.finditer(rf"\b{re.escape(last)}\b", context,
                                  re.IGNORECASE):
                pre = context[max(0, mm.start() - len(g) - 1):mm.start()]
                if glow.startswith(_norm(pre + last)[-len(glow):]
                                   if len(pre + last) >= len(g) else "\0"):
                    continue
                standalone = True
                break
            if standalone:
                return [g, last], evs[0][:300]
    return None


def _f3_ore(gold: str, context: str) -> tuple[list[str], str] | None:
    """Surface variant: plural / hyphen-space / digit-word."""
    g = gold.strip()
    if not g:
        return None
    evs = _sentences_with(context, g)
    ctx_low = (context or "").lower()
    glow = g.lower()

    if glow.endswith("s") and len(g) > 3 and re.search(
            rf"\b{re.escape(glow[:-1])}\b", ctx_low):
        return [g, g[:-1]], (evs[0][:300] if evs else "")
    if re.search(rf"\b{re.escape(glow)}s\b", ctx_low) and len(g) > 3:
        return [g, g + "s"], (evs[0][:300] if evs else "")

    if "-" in glow and re.search(rf"\b{re.escape(glow.replace('-', ' '))}\b",
                                 ctx_low):
        return [g, g.replace("-", " ")], (evs[0][:300] if evs else "")
    if " " in glow and re.search(rf"\b{re.escape(glow.replace(' ', '-'))}\b",
                                 ctx_low):
        return [g, g.replace(" ", "-")], (evs[0][:300] if evs else "")

    if glow in _WORD_DIGIT and re.search(rf"\b{_WORD_DIGIT[glow]}\b", ctx_low):
        return [g, _WORD_DIGIT[glow]], (evs[0][:300] if evs else "")
    for d, w in _WORD_DIGIT.items():
        if glow == w and re.search(rf"\b{d}\b", ctx_low):
            return [g, d], (evs[0][:300] if evs else "")
    return None


def _f2_ore(gold: str, context: str, family: str) -> tuple[list[str], str] | None:
    """Slot confusion: the gold-bearing sentence also names a DIFFERENT
    person-like entity (the classic author-vs-work trap)."""
    if family not in ("qa_work", "qa_place", "qa_other"):
        return None
    g = gold.strip()
    if len(g) < 3:
        return None
    evs = _sentences_with(context, g)
    if not evs:
        return None
    gold_words = set(_norm(g).split())
    for ev in evs[:3]:
        for m in _NAME_LIKE.finditer(ev):
            name = m.group(0).strip()
            if not gold_words & set(_norm(name).split()):
                return [g, name], ev[:300]
    return None



_F4_PRONOUN_RE = re.compile(
    r"\b(this|these|the one|one of these|this one|one of them|he|she|"
    r"it|they)\b", re.I)

_F4_STOPWORDS = frozenset({
    "the", "a", "an", "in", "on", "at", "it", "its", "he", "she", "this",
    "that", "these", "they", "there", "their", "his", "her", "as", "by",
    "for", "from", "with", "of", "to", "and", "but", "or", "is", "was",
    "are", "were", "be", "been", "has", "have", "had", "doc", "tle"})


def _f4_ore(gold: str, context: str, question: str,
            family: str) -> tuple[list[str], str] | None:
    """Mine coreference traps from training examples."""
    if family not in ("qa_other", "qa_work", "qa_place", "qa_person"):
        return None
    q = question or ""
    is_bare_list = ("," in q and len(q.split()) <= 14
                    and not re.search(r"\b(what|who|when|where|which|how)\b",
                                      q, re.I))
    if not _F4_PRONOUN_RE.search(q) and not is_bare_list:
        return None
    g = gold.strip()
    if len(g) < 3:
        return None
    evs = _sentences_with(context, g)
    if not evs:
        return None
    gold_words = set(_norm(g).split())
    for ev in evs[:3]:



        for m in _CAP_SPAN.finditer(ev):
            rival = m.group(0).strip()
            if len(rival) < 3:
                continue
            if gold_words & set(_norm(rival).split()):
                continue
            return [g, rival], ev[:300]



        for m in re.finditer(r"\b[A-Z][a-z][\w'&.\-]*", ev):
            rival = m.group(0).strip()
            if rival.lower() in _F4_STOPWORDS:
                continue
            if gold_words & {_norm(rival)}:
                continue
            return [g, rival], ev[:300]
    return None


def mine_ore(train_items: list[dict], *,
             max_per_family: int = 6,
             f4: bool = False) -> dict[str, list[dict]]:
    """Implementation of mine ore."""
    from .sampler import _norm_family
    by_fam: dict[str, list[dict]] = {}
    for it in train_items:
        fam = _norm_family(str(it.get("task_type") or ""))
        if not fam:
            continue
        golds = [str(a) for a in (it.get("answers") or []) if str(a).strip()]
        if not golds:
            continue
        gold = sorted(golds, key=len)[-1]



        nested_cover = len(golds) > 1 and any(
            _norm(a) != _norm(b)
            and (_norm(a) in _norm(b) or _norm(b) in _norm(a))
            for a in golds for b in golds)
        ctx = str(it.get("context") or "")
        q = str(it.get("question") or it.get("task_description") or "")
        ore = None
        if not nested_cover:
            r = _f1_ore(gold, ctx)
            if r:
                ore = {"mine_type": "F1", "candidates": r[0],
                       "evidence": r[1]}
        if ore is None:
            r = _f2_ore(gold, ctx, fam)
            if r:
                ore = {"mine_type": "F2", "candidates": r[0],
                       "evidence": r[1]}
        if ore is None and f4:
            r = _f4_ore(gold, ctx, q, fam)
            if r:
                ore = {"mine_type": "F4", "candidates": r[0],
                       "evidence": r[1]}
        if ore is None:
            r = _f3_ore(gold, ctx)
            if r:
                ore = {"mine_type": "F3", "candidates": r[0],
                       "evidence": r[1]}
        if ore is None:
            continue
        ore.update({"train_id": str(it.get("id") or ""),
                    "question": q[:220], "gold": gold,
                    "task_type": fam})
        bucket = by_fam.setdefault(fam, [])
        if len(bucket) < max_per_family * 3:
            bucket.append(ore)

    out: dict[str, list[dict]] = {}
    order = ("F1", "F2", "F4", "F3") if f4 else ("F1", "F2", "F3")
    for fam, ores in by_fam.items():
        picked: list[dict] = []
        for t in order:
            for o in [x for x in ores if x["mine_type"] == t]:
                if len(picked) >= max_per_family:
                    break
                picked.append(o)
        out[fam] = picked[:max_per_family]
    return out




_CARD_PROMPT = """You are writing worked-example cards that teach a weaker student model HOW to pick the exact answer span in open-book QA.

For each practice item below you get: the question, the decisive evidence sentence from the retrieved context, TWO candidate spans that both appear in the context, and the correct gold answer (this is a TRAIN question — teaching from it is allowed and intended).

Write ONE card per item in EXACTLY this format (N = the item number):

### CARD N
slot: <person | work/title | place | date/year | number | organization | other>
why: <ONE sentence: the decision rule that picks the gold over the rival candidate — e.g. "the grader's expected form is the bare surname when the context's decisive sentence introduces it that way" or "the question asks for the BOOK, so the author name next to it is a trap">
### END

Rules:
- The 'why' must state the DECISION PRINCIPLE, never just "the answer is X".
- Do not mention item numbers, datasets, or that this is training data.
- Keep each why under 40 words.

Items:
__ITEMS_BLOCK__
"""


def write_cards_for_family(family: str, ores: list[dict],
                           *, max_cards: int = 3) -> list[dict]:
    """Teacher-write up to max_cards cards for one family's ores.

    Returns card dicts {family, mine_type, train_id, q, evidence,
    candidates, picked, slot, why}. Teacher failures return []."""
    from .teacher import _chat_optimizer_resilient
    if not ores:
        return []
    blocks = []
    for i, o in enumerate(ores, 1):
        blocks.append(
            f"[Item {i}]\n"
            f"Question: {o['question']}\n"
            f"Evidence: \"{o['evidence']}\"\n"
            f"Candidate A: {o['candidates'][0]}\n"
            f"Candidate B: {o['candidates'][1]}\n"
            f"Correct answer: {o['gold']}\n")
    user = _CARD_PROMPT.replace("__ITEMS_BLOCK__", "\n".join(blocks))
    system = ("You are a precise instructional designer for QA span "
              "selection. Output only the cards in the requested format.")
    resp, _usage = _chat_optimizer_resilient(
        system=system, user=user, max_completion_tokens=4096, retries=3,
        stage="qa_precedent_cards")
    return _parse_cards(family, ores, resp or "", max_cards=max_cards)


def _parse_cards(family: str, ores: list[dict], text: str,
                 *, max_cards: int) -> list[dict]:
    cards: list[dict] = []
    chunks = re.split(r"###\s*CARD\s+(\d+)", text)

    for i in range(1, len(chunks) - 1, 2):
        try:
            idx = int(chunks[i]) - 1
        except ValueError:
            continue
        if idx < 0 or idx >= len(ores):
            continue
        body = chunks[i + 1].split("### END")[0]
        ore = ores[idx]
        slot_m = re.search(r"^slot:\s*(.+)$", body, re.MULTILINE)
        why_m = re.search(r"^why:\s*(.+)$", body, re.MULTILINE)
        card = {
            "family": family,
            "mine_type": ore["mine_type"],
            "train_id": ore["train_id"],
            "q": ore["question"],
            "evidence": ore["evidence"],
            "candidates": list(ore["candidates"]),
            "picked": ore["gold"],
            "slot": (slot_m.group(1).strip() if slot_m else ""),
            "why": (why_m.group(1).strip() if why_m else ""),
        }
        cards.append(card)
        if len(cards) >= max_cards:
            break
    return cards




def lint_card(card: dict, *, train_ids: set[str],
              golds_by_id: dict[str, list[str]] | None = None,
              max_card_chars: int = 600) -> str | None:
    """Return a rejection reason, or None when the card passes.

    * train_id must be on the TRAIN whitelist (leakage firewall);
    * picked must be one of the train item's gold strings when golds_by_id
      is provided (a card teaching a non-gold pick is poison);
    * a real decision rationale is required (pure answer-listing cards are
      the 背题 pattern this module exists to replace);
    * the rendered card must fit the token budget."""
    tid = str(card.get("train_id") or "")
    if train_ids and tid not in train_ids:
        return f"train_id {tid!r} not on the train whitelist"
    picked = str(card.get("picked") or "").strip()
    if not picked:
        return "empty picked"
    if golds_by_id is not None:
        golds = {_norm(g) for g in (golds_by_id.get(tid) or [])}
        if golds and _norm(picked) not in golds:
            return f"picked {picked!r} is not a gold of train item {tid!r}"
    why = str(card.get("why") or "").strip()
    if len(why) < 20:
        return "no decision rationale (背题 pattern: answer without a why)"
    blob = " ".join([str(card.get("q") or ""), str(card.get("evidence") or ""),
                     " ".join(card.get("candidates") or []),
                     str(card.get("picked") or ""), why])
    if len(blob) > max_card_chars:
        return f"card too long ({len(blob)} > {max_card_chars} chars)"
    return None


def render_char_len(card: dict) -> int:
    return len(render_precedent_block(str(card.get("family") or ""),
                                      [card]))
