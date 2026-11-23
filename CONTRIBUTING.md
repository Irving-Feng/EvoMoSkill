# Contributing to EvoMoSkill

For a bug report, include the command or API call you used, the behavior you expected, what happened and the version you ran. A small synthetic example makes a problem easier to reproduce. For a vulnerability or exposed credential, use the [private reporting instructions](SECURITY.md).

## Make a change

Set up a Python 3.10+ environment in your checkout and install the development tools.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

The default suite runs offline. Add a focused regression test when fixing a bug, and update the guide or command reference if a user's workflow changes. In your pull request, describe the observable change, how to exercise it and the checks you ran. [Development checks and documentation preview](docs/contributing.md)
