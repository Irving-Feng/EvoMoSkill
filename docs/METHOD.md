# How EvoMoSkill learns skills

A household agent trying to find an object needs a search procedure. A rule that sends it to the right place for one object can send it to the wrong place for another. EvoMoSkill gives the agent a shared procedure and lets a router add one expert for tasks that call for more specific guidance. The student stays frozen while the optimizer edits the skill text and the descriptions that determine when to use each expert.

![The optimizer traces a failure to an editable part of the library, proposes a change and tests it against the current instructions.](figures/evomoskill-overview.png)

## What the student reads

The **shared skill** holds instructions that apply across task families. Each **expert** pairs a procedure with a short **routing scope** describing the tasks it serves. For a new task, the router selects an expert or abstains. The student receives the task, the shared instructions and, if selected, that expert's procedure.

## How a failed attempt becomes an edit

EvoMoSkill uses **Credit-Assigned Gradient Descent (CreAGD)** to decide which part of the library to edit. Consider a student that followed a valid procedure for the wrong task. Rewriting the procedure could harm the tasks it already serves. Changing its routing scope addresses the cause of this failure.

| What the optimizer finds | Diagnosis | Proposed action |
| --- | --- | --- |
| A family needs a procedure that no expert covers | Coverage | Draft a new expert and its scope |
| An active instruction led the student astray | Misguide | Correct that instruction |
| An active skill omits a prerequisite or step | Missing | Add the missing guidance |
| The router selected an unsuitable expert | Routing | Revise the routing scope |
| The student struggles even with appropriate guidance, or the cause is unclear | Capability | Defer the edit |

1. **Assign the feedback.** The teacher examines the training task, the student's trajectory, the active skills and available reference behavior. It groups related diagnoses by the shared skill, expert or scope that could address them. This group of diagnoses is the *textual gradient*.
2. **Draft a change.** The optimizer proposes bounded insertions, deletions or replacements for an existing skill. For an uncovered family, it drafts a complete expert. For a routing error, it can change the scope alone.
3. **Compare on the affected tasks.** The current library and the candidate face the same tasks over repeated trials. A shared edit is tested across the batch. An expert edit is tested on the family it serves. The comparison counts both gains and stable regressions, where every current-library trial succeeds and every candidate trial fails.
4. **Decide whether to keep it.** Expert gates consider paired gains, consistency across repetitions, earlier success rates and held-out family checks. Shared edits receive broader regression and validation checks because every task will see them.
5. **Use what the comparison taught.** The optimizer records drafts and reasons for rejection by update target. Later proposals can use that history. An admitted expert can be refined, and sustained deterioration can take it out of active routing.

## Protocol settings

The four training configurations use seed 42, a batch size of 32, five candidate perspectives per text target, three paired gate trials and a 16,384-token output budget. Student, router and gate temperature are 0.1. Teacher temperature is 1.0.

| Benchmark | Train / validation / test | Task budget | Epochs | Expert capacity |
| --- | ---: | --- | ---: | ---: |
| ALFWorld | 90 / 24 / 134 | 50 steps | 6 | 7 |
| ScienceWorld | 60 / 18 / 149 | 40 steps | 6 | 11 |
| SearchQA | 400 / 200 / 1,400 | 1 answer | 4 | 6 |
| SpreadsheetBench | 80 / 40 / 280 | 30 training turns | 4 | 4 |

SkillLearnBench uses a separate task-family plugin and a Docker verifier. [SkillLearnBench walkthrough](https://github.com/Irving-Feng/EvoMoSkill/blob/main/benchmarks/SkillLearnBench/README.md)

To run these configurations, select a library on validation tasks, then evaluate it on the test split. [Training and evaluation commands](REPRODUCTION.md)
