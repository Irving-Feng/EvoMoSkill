# EvoMoSkill

EvoMoSkill teaches a frozen language-model agent by editing the instructions it reads. Every task receives a shared skill. A router can add one expert with a procedure for that kind of task. Both the instructions and the descriptions used for routing are readable after training.

**Start with ALFWorld.** Follow a student through text-based household tasks, train for one epoch and open the instructions it learned. [Install EvoMoSkill](guide/installation.md) · [Train your first library](guide/quickstart.md)

| If you want to… | Read |
| --- | --- |
| Understand why a failed task leads to a particular edit | [How skill evolution works](METHOD.md) |
| Set up a simulator or load benchmark workbooks | [Prepare benchmark data](guide/data.md) |
| Change training budgets or model deployments | [Configure a run](guide/configuration.md) |
| Run the paper configuration and evaluate a selected library | [Train and evaluate](REPRODUCTION.md) |
| Load a library from Python or inspect its Markdown | [Skill library format and API](guide/library.md) |
| Look up a command or service setting | [CLI options](reference/cli.md) · [Environment variables](reference/environment.md) |
