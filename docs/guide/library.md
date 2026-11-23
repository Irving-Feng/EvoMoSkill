# Skill library format and Python API

A training run saves the instructions an agent reads and the routing scopes used to select them. Open `shared.md` to read the common procedure. Look up an expert in `route_cards.json`, then open its corresponding `routed/<id>.md` to read the specialized procedure.

## Load a library and see the student's instructions

After the ALFWorld quick start, the following snippet shows the shared instructions alone and, if there is an active expert, the text the student receives when the router selects it.

```python
from evomoskill import SkillLibrary

library = SkillLibrary.load_or_init("outputs/alfworld-first", kmax=7)
print(library.context_for(None))
if library.active:
    expert = library.active[0]
    print(expert.route_card)
    print(library.context_for(expert.id))
```

Use the directory containing `library.json`. For an existing library, the saved capacity takes precedence over the supplied `kmax`. If the directory has no index, `load_or_init()` initializes an empty library. To check that you have pointed to a saved run, use `evomoskill-inspect outputs/alfworld-first`.

## Create a library from Python

Run this example with a new output directory. `next_id()` allocates an expert ID, and `save()` writes both the machine-readable state and the Markdown instructions.

```python
from evomoskill import RoutedSkill, SharedSkill, SkillLibrary

library = SkillLibrary("outputs/my_library", kmax=4)
library.shared = SharedSkill(content="Read the passage before answering.")
expert = RoutedSkill(
    id=library.next_id(),
    family="qa_date",
    content="For a year question, return the year supported by the passage.",
    route_card="Questions asking when an event happened.",
    signature_keywords=["year", "date"],
)
library.add_routed(expert)
library.save()
```

## Artifact schema

The run directory holds both readable skills and the state needed to reload them.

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
| `shared.md` | Instructions shared by all tasks |
| `routed/<id>.md` | Routed-expert body |
| `routed/<id>.meta.json` | Full routed-expert record, including evidence, lineage, counters, scope, and status |
| `route_cards.json` | Active expert IDs, scope descriptions, signature keywords and support counts |
| `assignments.jsonl` | Accepted training task-to-channel records |
| `router_cache.json` | Task-description keys mapped to expert IDs, with `none` representing abstention |
| `precedents.json` | Optional family-keyed, de-identified precedent cards |

`load_or_init()` restores skill text and metadata from `library.json`. To change instructions programmatically, use a library mutation method and call `save()`. It synchronizes the JSON state, Markdown files and routing index.

Library `meta` initially contains `epochs_completed`, `next_id`, and `created`. SearchQA libraries may also carry `qa_output_contract`, which evaluation uses to preserve the prompt contract used during training.

Training also writes `config.json`. When evaluating this library, pass `--load_run_config` to restore the supported routing and prompt-injection settings.

## Data model

The package root exports `RoutedSkill`, `SharedSkill`, and `SkillLibrary` (as well as `EvoMoSkillConfig`). `Evidence` and protected-block helpers are available from `evomoskill.library`.

### `Evidence`

```text
Evidence(
    epoch: int,
    source_task_ids: list[str],
    lesson_texts: list[str],
    gate_delta: float = 0.0,
    operator: str = "birth",
    note: str = "",
)
```

Evidence records why a skill revision occurred. Conventional operators include `birth`, `rewrite`, `promote`, `demote`, `merge`, `split`, `retire`, and `init`. `to_dict()` serializes the record. `Evidence.from_dict(d)` restores it.

### `SharedSkill`

Fields are `content`, `version`, `evidence`, `lineage`, and `last_epoch`. The shared body may be empty. `add_evidence(ev)` appends evidence, increments `version`, and updates `last_epoch`. `record_lineage(op, epoch, **extra)` adds a timestamped operation record. `to_dict()` and `from_dict()` provide serialization.

### `RoutedSkill`

Construct an expert with an `id`, `content` and `route_card`. Optional fields track its scope, history and status.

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

`add_evidence()` and `record_lineage()` behave like their shared-skill counterparts. `to_dict()` and `from_dict()` serialize the complete record.

## `SkillLibrary` API

### State and capacity

| Member | Behavior |
|---|---|
| `active` | Active routed experts only |
| `K` | Number of active experts |
| `by_id(rid)` | Find an active or dormant expert and return `None` if absent |
| `next_id()` | Allocate `rNNN` and advance the ID counter |
| `capacity_available()` | Whether `K < kmax` |
| `snapshot_summary()` | Counts, approximate token costs, and per-expert routing/version/status summary |

### Token and routing summaries

| Member | Behavior |
|---|---|
| `shared_tokens()` | Estimated tokens in the shared skill |
| `routed_tokens(rid)` | Estimated tokens for one expert, or zero for no/unknown ID |
| `avg_routed_tokens()` | Mean estimated size across active experts |
| `cost(routed_id_counts=None)` | Shared plus average expert estimate. The caller adds `kappa * K` |
| `route_cards()` | Compact records for active experts only |

The optimizer estimates token counts using approximately four characters per token.

### Skill mutations

| Member | Behavior |
|---|---|
| `add_routed(sk)` | Add an expert and write its body/metadata |
| `replace_routed_content(rid, content, route_card, signature, ev)` | Rewrite an existing expert, add evidence, record lineage, and write its files |
| `set_shared(content, ev)` | Rewrite the shared skill with evidence and lineage |
| `promote_to_shared(rid, content, ev)` | Move routed content into the shared skill |
| `demote_from_shared(rid, content, ev)` | Move shared content into a new or existing routed expert |
| `retire(rid, epoch, reason)` | Move an active expert to the dormant pool without deleting its history |
| `revive(rid, epoch)` | Reactivate a dormant expert and return whether revival occurred |
| `merge_into(keep_id, drop_id, content, ev, route_card=None, signature=None)` | Absorb one expert into a survivor while retaining the survivor's identity |
| `split(...)` | Keep the source identity for half A, create half B with a new ID, and preserve source history |

`merge(...)` creates a new ID and retires both source experts. Use `merge_into()` to retain the surviving expert's ID.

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

`record_assignment()` appends the assignment and adds its task ID to the selected expert's support set. `cache_route()` stores `none` for `None`. `lookup_cached_route()` maps that sentinel back to `None`. A missing cache key also returns `None`, so callers that must distinguish “missing” from “cached abstention” should inspect `router_cache` explicitly.

### Prompt composition

| Member | Behavior |
|---|---|
| `context_for(routed_id)` | Nonblank shared body followed by the selected nonblank expert body |
| `context_for_qa(family)` | Share base with family sections removed, plus only the matching SearchQA family section |
| `context_for_qa_v5(routed_id, family)` | Share base, matching family section, optional routed expert, then matching precedent cards |

All three paths filter internal format markers when `detox_on_inject` is true (the default). SearchQA family sections use `<!-- FAMILY_SECTION <family> -->` markers inside the shared body. An unmatched family receives the shared base. With no family sections or precedents, `context_for_qa_v5()` reduces to the shared skill followed by the selected expert.

### Isolated candidates

`eval_clone(shared_override=None, routed_overrides=None, add_routed=None)` creates a gate-time copy with independent persistent fields. Routed overrides accept `content`, `route_card`, and `signature_keywords`. Added experts can also provide support IDs, birth epoch, and family. Precedents and detox settings are carried into the clone. `full_clone()` is the no-override equivalent.

The clone uses the same `out_root` as its parent. Keep it in memory during comparisons because calling `save()` writes to that directory.

## Protected rule blocks

The slow-update operation manages two marked regions.

- Shared instructions use `<!-- SLOW_UPDATE_START -->` through `<!-- SLOW_UPDATE_END -->`.
- Expert instructions use `<!-- CORE_RULES_START -->` through `<!-- CORE_RULES_END -->`.

| Helper | Behavior |
|---|---|
| `has_protected_field(body, kind)` | Whether both markers occur |
| `extract_protected_field(body, kind)` | Inner stripped content, or an empty string for an absent/malformed block |
| `replace_protected_field(body, kind, new_content)` | Remove prior blocks of that kind and append exactly one replacement |
| `enforce_protected_block(old_body, new_body, kind)` | Restore the old block byte-for-byte after a candidate edit and return `(fixed_body, restored)` |
| `tokenize(text)` | Lowercase alphanumeric token set used by lexical helpers |

`kind` is `shared` or `routed`. Ordinary candidate edits preserve these blocks. The slow-update writer changes them with `replace_protected_field()`.

## Evaluation behavior

At evaluation time, the loader retires active experts with zero training routing hits unless they carry direct A/B verification (`ab_verified=True`). By default this change lives in memory. Leave `EVOMOSKILL_EVAL_SAVE_SWEEP` unset to preserve the saved run. [Evaluate a library](../REPRODUCTION.md)
