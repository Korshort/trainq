# Contributing to trainq

Thanks for your interest! trainq aims to stay small, dependency-light, and easy
to read. Contributions of all sizes are welcome.

## Getting started

```bash
git clone https://github.com/Korshort/trainq && cd trainq
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"      # installs trainq + pytest
```

The quickest way to understand the moving parts is the no-GPU example in
[examples/](examples/) — it exercises the checkpoint watcher and hooks without a
GPU or a real model.

## Running tests

```bash
pytest -q
```

The unit tests (in `tests/`) cover the framework-agnostic pieces (`schema`,
`progress`, `checkpoint_tracker`) and need neither a GPU nor a running Redis.
CI runs them on Python 3.9–3.12.

## Guidelines

- **Keep the core dependency-light.** The only required runtime dependency is
  `redis`. Anything heavier (e.g. `huggingface_hub`) stays an optional extra.
- **Match the surrounding style.** Small, focused functions; comments explain
  *why*, not *what*.
- **Add a test** when you fix a bug or add behavior to `schema` / `progress` /
  `checkpoint_tracker`.
- **One logical change per PR.** Describe what and why in the PR body.

## Good first areas

- More log-format parsers in `trainq/progress.py` (each is a small, self-contained function).
- More recipes / walkthroughs in `examples/`.
- Tests and packaging improvements.

## Releasing (maintainers)

Releases are published to PyPI by a tag-triggered GitHub Actions workflow
(`.github/workflows/release.yml`).

1. Bump `version` in `pyproject.toml`.
2. Tag and push: `git tag v0.1.0 && git push origin v0.1.0`.
3. The workflow builds the sdist + wheel and publishes to PyPI.

Publishing authenticates with a PyPI API token stored as the repository secret
`PYPI_API_TOKEN`. Add it once at: GitHub repo → Settings → Secrets and variables
→ Actions → "New repository secret" (name `PYPI_API_TOKEN`, value the `pypi-...`
token). The token should be scoped to the `trainq` project.
