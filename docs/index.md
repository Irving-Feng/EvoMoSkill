# EvoMoSkill

EvoMoSkill evolves a **mixture of readable skills for a frozen student LLM**. It maintains a cross-family share skill, task-family experts, and a router that selects at most one expert or abstains. Optimization changes the external skill library and routing scopes—not student weights or benchmark scorers.

The optimizer uses **Credit-Assigned Gradient Descent (CreAGD)** to attribute failures, propose bounded skill or routing edits, evaluate candidates on the tasks they would serve, and accept revisions only after repeated, history-calibrated, and held-out checks.

> **Method-source release:** no trained artifacts, historical checkpoints, finished skill libraries, or benchmark result claims are shipped. Cold-start a new library on your own endpoints and data, then evaluate that library by passing its directory explicitly.

## Start here

| Guide | Purpose |
|---|---|
| [Installation](guide/installation.md) | Create an environment, install EvoMoSkill, and select benchmark extras. |
| [Quick start](guide/quickstart.md) | Build a toy library offline or opt in to the online SearchQA smoke run. |
| [Data preparation](guide/data.md) | Prepare external benchmark payloads and materialize the included splits. |
| [Configuration](guide/configuration.md) | Choose protocol or smoke settings and configure your own services. |
| [Method](METHOD.md) | Read the CreAGD procedure, expert lifecycle, and protocol hyperparameters. |
| [Library format](guide/library.md) | Construct, save, inspect, and load user-owned libraries. |
| [Pipeline reproduction](REPRODUCTION.md) | Repeat the training/evaluation workflow with a newly trained library. |

## Choose a workflow

| Workflow | Purpose | Live model calls |
|---|---|---|
| Offline toy quick start | Validate construction, routing context, serialization, and inspection. | None |
| Offline diagnostics | Check source resources, dependencies, and optional split counts. | None |
| Online SearchQA smoke | Exercise a reduced training pipeline with your own services. | **Yes; may incur charges** |
| Cold-start training | Optimize a new library from empty initial state. | Yes |
| User-library evaluation | Evaluate an explicitly supplied, unchanged library on test data. | Yes |

Smoke, limited, and strided runs validate execution only. Evaluation does not require teacher candidate generation, but it still invokes the student and usually the router.

## Core invariant

At deployment, the student receives the task, share skill, and zero or one routed expert. During optimization, training tasks drive edits, validation tasks support acceptance and selection, and test tasks remain reserved for final evaluation of the selected library.
