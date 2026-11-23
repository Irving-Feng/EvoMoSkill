# Skill libraries

An EvoMoSkill library is the trainable deployment state: one always-available share skill, zero or more routed experts, natural-language routing scopes, and evidence records. The student model remains frozen. At inference, the student receives the task, share skill, and at most one routed expert when the normal top-1 router is used.

Libraries are portable directories of JSON, JSONL, and Markdown. They can be constructed without model calls, trained from empty initial state, inspected with `evomoskill-inspect`, and evaluated by explicitly passing their directory. This release does not ship pre-trained library directories.

## Artifact schema

A complete working directory has this shape:

```text
my_library/
├── library.json
├── shared.md
├── route_cards.json
├── assignments.jsonl
├── router_cache.json
├── precedents.json
└── routed/
    ├── r001.md
    ├── r001.meta.json
    └── ...
```

`precedents.json` is optional and written only when precedent cards exist. `assignments.jsonl` can be empty. `library.json` and `shared.md` are the minimum files required by the inspection CLI.

| Path | Contents |
|---|---|
| `library.json` | `kmax`, `m_birth`, `m_gate`, serialized `shared`, `routed`, and `dormant` records, and library `meta` |
| `shared.md` | Share-skill body |
| `routed/<id>.md` | Routed-expert body |
| `routed/<id>.meta.json` | Full routed-expert record, including evidence, lineage, counters, scope, and status |
| `route_cards.json` | Compact active-expert routing index: `id`, `route_card`, `signature`, and `support_count` |
| `assignments.jsonl` | Accepted training task-to-channel records |
| `router_cache.json` | Task-description keys mapped to expert IDs, with `none` representing abstention |
| `precedents.json` | Optional family-keyed, de-identified precedent cards |

The serialized records in `library.json` include skill bodies as well as metadata. `load_or_init()` restores those records from JSON; it does not reconstruct state by rereading every Markdown body. Use the API followed by `save()` rather than editing only one representation. This keeps the central index, Markdown bodies, per-expert metadata, and route cards synchronized.

Library `meta` initially contains `epochs_completed`, `next_id`, and `created`. SearchQA libraries may also carry `qa_output_contract`, which evaluation uses to preserve the prompt contract used during training.

A user library directory may additionally contain a sanitized `config.json`. It is optional for loading and evaluation; `--load_run_config` explicitly restores its supported router/injection subset. No result metadata is required by the core library API.

## Data model

The package root exports `RoutedSkill`, `SharedSkill`, and `SkillLibrary` (as well as `EvoMoSkillConfig`). `Evidence` and protected-block helpers are available from `evomoskill.library`.

### `Evidence`

```python
Evidence(
    epoch: int,
    source_task_ids: list[str],
    lesson_texts: list[str],
    gate_delta: float = 0.0,
    operator: str = "birth",
    note: str = "",
)
```

Evidence records why a skill revision occurred. Conventional operators include `birth`, `rewrite`, `promote`, `demote`, `merge`, `split`, `retire`, and `init`. `to_dict()` serializes the record; `Evidence.from_dict(d)` restores it.

Keep evidence restricted to the training/validation process. Do not put test answers, credentials, private endpoints, or unrelated personal data into lesson text or notes.

### `SharedSkill`

Fields are `content`, `version`, `evidence`, `lineage`, and `last_epoch`. The share body may be empty. `add_evidence(ev)` appends evidence, increments `version`, and updates `last_epoch`; `record_lineage(op, epoch, **extra)` adds a timestamped operation record. `to_dict()` and `from_dict()` provide serialization.

### `RoutedSkill`

Required constructor fields are `id`, `content`, and `route_card`. Optional fields and defaults are:

| Field | Default | Meaning |
|---|---|---|
| `signature_keywords` | `[]` | Lexical hints associated with the scope |
| `support_task_ids` | `[]` | Training task IDs supporting the expert |
| `evidence` | `[]` | Serialized evidence records |
| `version` | `1` | Revision number |
| `status` | `"active"` | `"active"` or `"dormant"` |
| `born_epoch` | `0` | Creation epoch |
| `lineage` | `[]` | Skill operation records |
| `last_epoch` | `0` | Most recent evidence epoch |
| `routing_hits` | `0` | Training routing count |
| `gate_accepts`, `gate_rejects` | `0` | Gate outcomes |
| `family` | `""` | Task family served by the expert |
| `teaches_since_real_gain` | `0` | Teach calls since a family-level gain |
| `ab_verified` | `False` | Whether direct family A/B evidence protects the expert from zero-hit retirement |

`add_evidence()` and `record_lineage()` behave like their share-skill counterparts. `to_dict()` and `from_dict()` serialize the complete record.

## Construct, save, and restore

```python
from evomoskill import RoutedSkill, SharedSkill, SkillLibrary

library = SkillLibrary("outputs/my_library", kmax=4)
library.shared = SharedSkill(
    content="Read the task, use the available evidence, and verify the final answer."
)
library.add_routed(RoutedSkill(
    id="r001",
    family="qa_date",
    content="For date questions, return the date or year supported by the context.",
    route_card="Questions asking for a year, date, or duration.",
    signature_keywords=["year", "date"],
    ab_verified=True,
))
library.save()

restored = SkillLibrary.load_or_init("outputs/my_library", kmax=4)
print(restored.context_for("r001"))
```

`SkillLibrary(out_root, kmax, m_birth=4, m_gate=4)` initializes empty state and creates the output/routed directories. `load_or_init()` returns an empty library when `library.json` does not exist; otherwise it restores capacity, metadata, skills, assignments, cache, and optional precedents. Values stored in `library.json` take precedence over capacity arguments during loading.

Call `save()` after mutations that must survive restart. Some mutation helpers immediately write their changed Markdown/metadata body, but `save()` synchronizes the central index and other artifacts.

Inspect without modifying the library:

```bash
evomoskill-inspect outputs/my_library --hashes
evomoskill-inspect outputs/my_library --json
```

## `SkillLibrary` API

### State and capacity

| Member | Behavior |
|---|---|
| `active` | Active routed experts only |
| `K` | Number of active experts |
| `by_id(rid)` | Find an active or dormant expert; return `None` if absent |
| `next_id()` | Allocate `rNNN` and advance the ID counter |
| `capacity_available()` | Whether `K < kmax` |
| `snapshot_summary()` | Counts, approximate token costs, and per-expert routing/version/status summary |

### Token and routing summaries

| Member | Behavior |
|---|---|
| `shared_tokens()` | Cheap share-body token estimate |
| `routed_tokens(rid)` | Estimated tokens for one expert, or zero for no/unknown ID |
| `avg_routed_tokens()` | Mean estimated size across active experts |
| `cost(routed_id_counts=None)` | Share plus average routed estimate; caller adds `kappa * K` |
| `route_cards()` | Compact records for active experts only |

The token estimate is approximately four characters per token and is intended for gating/cost accounting, not provider billing.

### Skill mutations

| Member | Behavior |
|---|---|
| `add_routed(sk)` | Add an expert and write its body/metadata |
| `replace_routed_content(rid, content, route_card, signature, ev)` | Rewrite an existing expert, add evidence, record lineage, and write its files |
| `set_shared(content, ev)` | Rewrite the share skill with evidence and lineage |
| `promote_to_shared(rid, content, ev)` | Move routed content into the share skill |
| `demote_from_shared(rid, content, ev)` | Move share content into a new or existing routed expert |
| `retire(rid, epoch, reason)` | Move an active expert to the dormant pool without deleting its history |
| `revive(rid, epoch)` | Reactivate a dormant expert; return whether revival occurred |
| `merge_into(keep_id, drop_id, content, ev, route_card=None, signature=None)` | Absorb one expert into a survivor while retaining the survivor's identity |
| `split(...)` | Keep the source identity for half A, create half B with a new ID, and preserve source history |

`merge(...)` is retained for backward compatibility. It creates a new ID and retires both sources; new code should use `merge_into()` when survivor identity must be preserved.

### Assignments and cache

```python
library.record_assignment(
    task_id="train-example",
    task_desc="A training task description",
    task_type="qa_date",
    routed_id="r001",
    epoch=1,
    conf=0.9,
)
library.cache_route("normalized task description", "r001")
assert library.lookup_cached_route("normalized task description") == "r001"
```

`record_assignment()` appends the assignment and adds its task ID to the selected expert's support set. `cache_route()` stores `none` for `None`; `lookup_cached_route()` maps that sentinel back to `None`. A missing cache key also returns `None`, so callers that must distinguish “missing” from “cached abstention” should inspect `router_cache` explicitly.

### Prompt composition

| Member | Behavior |
|---|---|
| `context_for(routed_id)` | Nonblank share body followed by the selected nonblank expert body |
| `context_for_qa(family)` | Share base with family sections removed, plus only the matching SearchQA family section |
| `context_for_qa_v5(routed_id, family)` | Share base, matching family section, optional routed expert, then matching precedent cards |

All three paths filter internal format markers when `detox_on_inject` is true (the default). SearchQA family sections use `<!-- FAMILY_SECTION <family> -->` markers inside the share body. An unmatched family receives the share base. With no family sections or precedents, `context_for_qa_v5()` reduces to normal share-plus-routed composition.

### Isolated candidates

`eval_clone(shared_override=None, routed_overrides=None, add_routed=None)` creates a gate-time copy with independent persistent fields. Routed overrides accept `content`, `route_card`, and `signature_keywords`; added experts can also provide support IDs, birth epoch, and family. Precedents and detox settings are carried into the clone. `full_clone()` is the no-override equivalent.

The clone uses the same `out_root` string. Treat it as an in-memory candidate: calling `save()` on it can write into that directory.

## Protected rule blocks

The module exposes `PROTECTED_MARKERS` and helpers for slow-update-controlled regions:

- Share skill: `<!-- SLOW_UPDATE_START -->` through `<!-- SLOW_UPDATE_END -->`.
- Routed expert: `<!-- CORE_RULES_START -->` through `<!-- CORE_RULES_END -->`.

| Helper | Behavior |
|---|---|
| `has_protected_field(body, kind)` | Whether both markers occur |
| `extract_protected_field(body, kind)` | Inner stripped content, or an empty string for an absent/malformed block |
| `replace_protected_field(body, kind, new_content)` | Remove prior blocks of that kind and append exactly one replacement |
| `enforce_protected_block(old_body, new_body, kind)` | Restore the old block byte-for-byte after a candidate edit and return `(fixed_body, restored)` |
| `tokenize(text)` | Lowercase alphanumeric token set used by lexical helpers |

`kind` is `shared` or `routed`. Protected blocks are a programmatic invariant: ordinary candidate edits cannot alter them; the trusted slow-update writer must use the replacement helper.

## Evaluation and library safety

The evaluator performs a pre-evaluation sweep that retires active experts with zero training routing hits unless `ab_verified=True`. This is **in memory by default**. Setting `EVOMOSKILL_EVAL_SAVE_SWEEP=1` writes the changed library back to its source directory; leave it unset for an unchanged evaluation library.

Use this discipline:

1. Select the library on validation evidence only.
2. Keep the selected directory and relevant routing settings unchanged; optionally record local hashes.
3. Evaluate `test/items.json` under your declared protocol, writing to a separate output root.
4. Do not revise skills, scopes, router settings, or library choice because of test output.
5. Keep test tasks and answers out of evidence, precedents, optimizer memory, and teacher prompts.

Optional precedent cards are de-identified optimizer state, not a license to include benchmark answers. Review generated libraries and logs before redistribution.
