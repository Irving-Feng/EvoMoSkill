# Security

## Report a vulnerability

[Open a private security advisory on GitHub](https://github.com/Irving-Feng/EvoMoSkill/security/advisories/new). Include the affected commit or package version, the command or component involved, steps to reproduce with synthetic inputs and the impact. Do not open a public issue for an unpatched vulnerability. Redact credentials and private task data from any excerpts. If a credential was exposed, revoke or rotate it with its provider.

## Run agents and handle their outputs

SpreadsheetBench runs model-generated Python. SkillLearnBench executes shell actions in Docker. Use a disposable environment and mount only the files needed for the task.

Store service credentials in the process environment or the repository's ignored `.env`. The trainer redacts `target_api_key` and `optimizer_api_key` in `config.json`. Trajectories can contain prompts and tool output, and prediction dumps can include reference answers. Review the specific files you attach to a report.
