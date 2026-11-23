# Review the target of a routed expert

Check whether the expert hard-codes the object to acquire. Within a task
family, the action can stay the same while the requested object changes.

Flag a heading or instruction that always selects a particular object or
restricts the target to a fixed list. An instruction to use the object named
in the current goal generalizes across the family.

Allow fixtures required by the task family, destinations specified by the
goal, and explicitly conditional examples. Skip the read-only CORE_RULES
block. Report a finding only when the text clearly restricts the target.

# Output (STRICT JSON)

```json
{
  "primed": false,
  "confidence": "high",
  "reason": "<one line: which line primed, or 'no prime found'>"
}
```
