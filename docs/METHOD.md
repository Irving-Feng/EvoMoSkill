# EvoMoSkill and Credit-Assigned Gradient Descent

This document describes the algorithm implemented by this method-source repository. All libraries are trained by the user; no trained artifacts or benchmark outcome claims are included.

## 1. What is optimized?

EvoMoSkill freezes the student model and optimizes external, readable state:

- a **share skill** containing procedures that transfer across task families;
- up to `K_max` **expert skills**, each specializing in a task family;
- **router scopes** that decide which expert, if any, applies to a task.

For a task `x`, the student receives the share skill and at most one routed expert:

```text
student input = task x + share skill + expert[g(x; library)]
```

The router may abstain, in which case only the share skill is used. Skill learning changes neither model weights nor the benchmark scorer. Training proposes candidate libraries and routers, validation supports acceptance and selection, and the test split is reserved for final evaluation of the selected library.

This joint view is important. Optimizing only the text answers “what procedure should the agent follow?” EvoMoSkill also optimizes “where should this procedure apply?”

## 2. Why a mixture instead of one long skill?

A single skill applies every revision to every task. A rule that helps one family can consequently damage another. Concatenating a library does not solve the problem: irrelevant instructions remain in context and may conflict with the relevant procedure.

EvoMoSkill localizes both guidance and edits. The share skill accumulates cross-family invariants; experts absorb family-specific procedures; scope updates repair misrouting without rewriting otherwise useful skill text. The router supplies at most one expert, limiting irrelevant injected context.

## 3. CreAGD: five stages per optimization step

### 3.1 Forward execution and credit assignment

The frozen student executes each selected training task for repeated trials. A teacher compares failed student trajectories with successful demonstrations on the **same training task**, while inspecting the skill text and router scope that were active.

Failures are assigned to an editable target only when the evidence supports an intervention:

| Diagnosis | Evidence | Update target |
|---|---|---|
| `Coverage` | No dedicated expert covers the family | Propose a new expert and its scope |
| `Misguide` | Following a skill rule contributes to failure | Repair the responsible skill text |
| `Missing` | A required action or prerequisite is absent | Add to the responsible skill text |
| `Routing` | The selected expert does not fit the task | Repair router scope |
| `Capability` | Correct actions fail, or attribution is uncertain | Defer the edit |

Family-wide evidence is assigned to the share skill; family-local evidence is assigned to an expert. Aggregating diagnoses by target forms a **textual gradient**. This is credit assignment over documents and scopes, not a numerical gradient through the LLM.

### 3.2 Bounded textual and routing descent

For each skill-text target, the optimizer proposes drafts from different perspectives. Existing skills are changed through at most `B` local insertions, deletions, or replacements; a newly created expert is drafted in full. Instance-specific answers and duplicated procedures are rejected.

Routing descent is separate: it edits expert scopes without changing skill bodies. A proposed scope must cover enough target-family training tasks and avoid checked non-target tasks before the expert can be admitted.

### 3.3 Scope-conditioned paired evaluation

Candidates are compared with the unchanged incumbent on the tasks they would actually serve:

- share-skill candidates: the current training batch;
- existing-expert candidates: the corresponding family portion of the batch;
- new-expert candidates: target-family tasks routed to that expert by the temporary router.

Only the candidate component changes. Other skill texts and the incumbent router remain controlled. Both systems run repeated trials on every selected task, producing a net gain and a **stable regression count**: tasks that succeed in every incumbent run but fail in every candidate run.

This avoids hiding damage to one family inside aggregate changes over unrelated families.

### 3.4 History-calibrated acceptance and held-out validation

An expert candidate must pass complementary checks:

1. **Current gain and regression:** positive net gain with limited stable regressions.
2. **Historical calibration:** gain remains positive when the current incumbent draw is replaced by its historical training success rate, guarding against an unusually weak incumbent draw.
3. **Rollout consistency:** enough individual repetitions show positive paired gains.
4. **Held-out validation:** paired family validation for experts, or global validation for the share skill, rejects substantial success loss and excessive stable regressions.

Share-skill updates emphasize bounded cross-family regressions rather than requiring positive training gain at every step. Accepted edits and scope repairs produce the next library and router.

### 3.5 Optimizer memory accumulation

Rejected drafts, outcomes, and rejection reasons are stored per update target. Records remove task identifiers and replace concrete entities with roles, retaining reusable failure structure rather than benchmark answers. Future proposals retrieve this memory to avoid repeating rejected edits and to refine promising directions.

## 4. Skill lifecycle

```text
empty library
    -> candidate expert
    -> apprentice expert (admitted after training + validation checks)
    -> established expert (improved by subsequent feedback)
    -> retired expert (sustained deterioration)
    -> inactive work-in-progress draft (available for later revision)
```

The share skill remains active once introduced. Experts are monitored on designated training/validation tasks. Repeated admission failures trigger a cooldown. Retirement suppresses deployment without destroying accumulated optimizer memory.

## 5. Protocol hyperparameters

The files under `configs/paper/` are the executable source for these settings.

| Setting | Value |
|---|---|
| Random seed | 42 |
| Student / router / gate temperature | 0.1 |
| Teacher temperature | 1.0 |
| Maximum output tokens | 16,384 |
| Batch size | 32 |
| Candidate perspectives per text target | 5 |
| Paired gate trials | 3 |

| Benchmark | Train / validation / test | Max steps | Epochs | `K_max` | Metric |
|---|---:|---:|---:|---|---|
| ALFWorld | 90 / 24 / 134 | 50 | 6 | 7 | Unseen task success |
| ScienceWorld | 60 / 18 / 149 | 40 | 6 | 11 | Official task score |
| SearchQA | 400 / 200 / 1,400 | 1 | 4 | 6 | Exact match |
| SpreadsheetBench | 80 / 40 / 280 | 30 training turns | 4 | 4 | Hard workbook accuracy |
| SkillLearnBench | 51 / 18 / 26 | Integration-specific | Integration-specific | Integration-specific | Binary task success |

These are protocol inputs, not claims about the outcome of running them. Quickstart configuration deliberately reduces budgets and is intended only to validate execution.

## 6. Reproducing the pipeline

Reproduction in this release means **running the method on your own endpoints and data to train a new library from empty initial state**, then evaluating that library. It does not promise recovery of any previously reported value.

Repeatability requires recording your student, teacher, and router deployment IDs; decoding parameters; benchmark data revisions; environment and dependency versions; split manifests; configuration; and random seed. Hosted-model changes and stochastic execution can change behavior even with an unchanged YAML file.

Training and validation tasks guide optimization. Test tasks and answers must not be supplied to the teacher for revision, used in optimizer memory or scope updates, or used to choose a library. Multiple candidates, repeated rollouts, and held-out validation can be computationally expensive. A smoke run validates the pipeline only.

See [Reproducing the training/evaluation pipeline](REPRODUCTION.md) for commands.

## 7. Limitations

Candidate generation and repeated validation increase token and wall-clock cost. Imperfect or shifting task-family boundaries can produce poor scopes and negative transfer. Teacher attribution errors can propagate into edits. Stochastic gates can accept unhelpful edits or reject useful ones despite repeated checks. Larger expert populations increase routing complexity, and behavior beyond a user's evaluated capacities and environments must be established empirically rather than assumed.
