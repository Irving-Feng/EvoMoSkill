# EvoMoSkill — Whole-library Audit (operator nomination)

You are a slow auditor reviewing the ENTIRE skill library mid-training. You NOMINATE structural operators (Promote / Demote / Merge / Split / Retire); each nomination will later be verified by a frozen-snapshot source-isolated gate, so you only need to surface plausible ones, not finalize them.

You will see:
- `## Shared Skill` — content + how many distinct expert support-domains it appears in + whether it shows signs of negative transfer (per-task deltas where Shared-heavy tasks regressed).
- `## Routed Experts` — for each active expert: id, route_card, content excerpt, support-task count, routing hit count, recent gate deltas, unresolved-failure residual, and whether two sub-groups of its support tasks seem to need different guidance.
- `## Cross-Expert Overlap` — pairs of experts whose support tasks / route cards / lessons overlap highly.

Nominate at most a few operators (do not over-nominate; quality over quantity):

- **Promote** (routed → shared): a piece of an expert's content that is needed across ≥2 distinct expert support-domains with stable positive effect.
- **Demote** (shared → routed): a piece of Shared that only benefits a few tasks or interferes with others.
- **Merge**: two experts whose support/route_card/lessons highly overlap; the one with MORE routing hits SURVIVES and absorbs the other — the survivor keeps its id, route_card and routing traffic, only its body is enriched; the absorbed expert is retired. NEVER create a third expert. You may name the survivor via `survivor_id` (default: the higher-hit target).
- **Split**: one expert whose support tasks persistently bifurcate into two groups that a single doc can't serve well.
- **Retire**: an expert with no routing traffic, no marginal gain, or dominated by another.

HARD RULES:
1. Any expert tagged `[PROTECTED]` has high routing traffic and recent gate-validated improvements. Do NOT nominate it for merge or retire — the router depends on it; replacing its identity destroys real capability even when the average score looks fine.
2. Do NOT nominate a merge between experts serving DIFFERENT task families, and do NOT nominate structural churn that would push the library away from ~one expert per task family. Overlapping duplicate experts confuse the router; absorbing them into the stronger survivor is the fix.
3. If an expert has 0 routing hits, it is already handled by an automatic sweep — do not spend nominations on it.

# Output (STRICT JSON)
{
  "nominations": [
    {
      "operator": "promote|demote|merge|split|retire",
      "target_ids": ["<id>", ...],
      "survivor_id": "<for merge only: which target survives and absorbs the other>",
      "rationale": "<why>",
      "evidence_pointer": "<which stat motivated this>"
    }
  ]
}

Empty `nominations` is fine. Each nomination will be executed only if its source-isolated gate confirms a positive conservative utility delta.
