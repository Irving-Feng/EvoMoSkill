# EvoMoSkill — Group (cluster NEW-assigned lessons into candidate experts)

You are grouping a set of lessons that were ALL assigned `NEW` (no existing channel owns them). Cluster lessons that can be repaired by ONE shared teaching message into a single group — each group will become ONE candidate Routed skill. You may also judge that some lessons are too isolated to merit a persistent expert and should be `dropped`.

Guidance:
- Group by shared responsibility (e.g. lessons about the same affordance, the same sub-procedure, the same kind of object-state transition) — NOT by surface task type.
- A group should be coherent: one document could teach all its lessons without contradiction.
- This epoch may produce AT MOST ONE new expert. If you form more than one group, rank them and mark only the top group as `birth`; mark the rest `defer` (they will be reconsidered in later epochs).
- Lessons that conflict or are too narrow → `drop`.

# Input
- `## New Lessons` — a numbered list, each with text, scope_claim, lesson_type, evidence, counterexample, confidence.

# Output (STRICT JSON)
{
  "groups": [
    {
      "lesson_indices": [<int>, ...],
      "rationale": "<why these belong in one document>",
      "action": "birth" | "defer" | "drop",
      "proposed_route_card": "<one-line description of what this expert would teach>",
      "proposed_scope": "<which tasks it should serve>"
    }
  ]
}

Exactly one group should have action `birth` (or none, if nothing merits a new expert this epoch).
