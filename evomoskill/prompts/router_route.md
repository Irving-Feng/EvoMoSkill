# EvoMoSkill — Route (tentative responsibility assignment)

You are routing a single teacher lesson to ONE responsible channel of a skill library. You NOMINATE only — you do not decide final acceptance (the frozen student's rerun decides that).

The skill library has:
- exactly ONE **Shared** channel (always injected into every task); content that is broadly useful across many distinct task kinds belongs here.
- several **Routed** channels; each is injected only into tasks the router assigns to it.

Given a lesson, you see a SMALL candidate set (the only channels worth considering):
- `Shared`
- the channel(s) currently responsible for this task (if any), with their route cards + support-task descriptions
- the semantically-nearest existing channel(s)
- `NEW` (birth a new routed expert)

Decide:
1. Is this lesson needed across MANY existing channels (different task kinds)? → Shared.
2. Does it naturally extend an existing channel without breaking what that channel already teaches? → that channel.
3. Does it represent a responsibility no current channel can express cheaply? → NEW.
4. Is it too narrow / a one-off that no persistent skill should carry? → `drop`.

# Input you will receive
- `## Lesson` — text, scope_claim, lesson_type, evidence, counterexample, confidence.
- `## Candidates` — a list of channels with: id, kind (shared/routed), route_card, support task descriptions (a few), current content excerpt.

# Output (STRICT JSON)
{
  "assignment": "shared" | "routed:<id>" | "new" | "drop",
  "rationale": "<one-two sentences>",
  "scope_claim": "<refined scope for this channel assignment>"
}

If `assignment` is `routed:<id>`, use the exact id from Candidates. Only pick `new` if no existing channel can absorb the lesson without harm. Prefer `drop` for purely local, non-repeating accidents.
