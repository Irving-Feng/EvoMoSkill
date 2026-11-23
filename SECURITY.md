# Security Policy

## Reporting a vulnerability

Please report security issues privately to the repository maintainers rather than opening a public issue. Include the affected version, reproduction steps, impact, and any suggested mitigation. Do not include real API keys, private datasets, user-trained libraries, or other secrets in the report.

## Credentials and local configuration

EvoMoSkill reads model credentials from environment variables or a local, ignored `.env` file. Only `.env.example` with blank or placeholder values should be committed. Rotate any credential that was accidentally shared.

Training redacts the two API-key fields in its persisted `config.json`, but this does not sanitize arbitrary logs, trajectories, prediction dumps, endpoints, filesystem paths, or free-form metadata. Review all generated files before sharing.

## Benchmark execution

Agent benchmarks may execute model-generated code or actions in simulators and workbooks. Run them in an isolated environment with least-privilege credentials, no access to private files, and resource limits appropriate for your infrastructure. SpreadsheetBench and SkillLearnBench warrant particular care because their workflows execute generated code or shell actions. Review third-party benchmark setup, licenses, and terms before obtaining data.

## Generated outputs and user libraries

Do not commit generated datasets, rollout directories, prediction outputs, workbook outputs, credentials, or user-trained libraries without an explicit review of their contents and distribution rights. Public configurations and documentation should contain no internal service URLs, access tokens, personal filesystem paths, private task data, benchmark answers, or unsupported outcome claims.

Keep test tasks and answers out of teacher prompts, optimizer memory, skill evidence, and scope updates. Evaluation outputs are not training data.

## Optional user-supplied inputs

SpreadsheetBench seed Markdown and template JSON paths are empty by default. If you supply either input, treat it as executable-prompt content: validate its origin, review embedded code, and do not include secrets or proprietary procedures in a public configuration.
