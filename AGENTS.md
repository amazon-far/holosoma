# Guidelines for coding agents

These apply to any change to holosoma, whether you are writing it or reviewing someone else's.
The goal is a diff that reads like the rest of holosoma and earns its place in core.

## Read the neighbouring code first

Before writing or judging code, read what it sits next to: sibling modules in the same package,
the base classes or managers it plugs into, and two or three existing implementations of the same
kind of thing (another reward term, robot preset, simulator backend, plugin). Take conventions from
that code, not from general Python taste:

- Configs are frozen dataclasses in `config_types`. Presets live in `config_values`, are registered
  in the family's registry, and are built with `dataclasses.replace` from an existing preset rather
  than written out in full.
- Observation, reward, termination and command terms follow the shape, naming and registration of
  the existing terms.
- Use the shared helpers in `holosoma.utils` (rotations, path loaders, torch import) and on the env
  and simulator interfaces rather than hand-rolling them.
- Log through `loguru`, not `print`. Match the type hints, docstring length, comment density,
  naming and module layout of the surrounding files.

## Reuse before you write

For every new function, class, term, config or script, search the repo for something that already
does the same job or nearly so. Search for the key operations and math, not just the name.

- Call or extend existing code instead of copying it with small edits.
- If new code differs from existing code only in a frame, body set, weighting, threshold or input
  source, make that a parameter or config field on the existing code. Do this only when the merged
  version is simpler than two copies, not when it needs a new abstraction for a single case.
- Use existing extension points (registries, manager terms, hooks, plugins, path loaders,
  simulator interfaces) instead of subclassing, patching or adding a parallel mechanism. Keep
  backend-specific code out of backend-agnostic layers.
- Don't introduce a concept under a new name, or re-derive a quantity the env, simulator or another
  manager already exposes.
- Within your own change, collapse repeated blocks into one loop, table or function. Don't add
  options, parameters or branches no caller uses.

## Keep core small

`docs/writing-extensions.md` is the boundary. Presets, robots, tasks and per-step behaviour can ship
as an extension package without touching core. Keep out of core:

- Experiment- or paper-specific code that only one project would use.
- Options, flags or branches threaded through shared code for a single use case.
- New dependencies in the core install, especially heavy or optional ones.
- Large assets, data files, checkpoints, one-off scripts and analysis code.

When a contribution only fits by bending core code, prefer adding a small, general extension point.

## Comments and docstrings

A docstring says what a thing does, takes and returns, matching the length of its neighbours. A
comment states a non-obvious invariant, a unit or coordinate convention, or why a workaround that
looks like a bug is needed, in a line or two. Leave out:

- Narration of the edit: "now", "no longer", "instead of", "changed to", "fixed", "previously".
- Restatements of what the next line plainly does.
- Reasoning, rejected alternatives, history or benchmark numbers. Those belong in the commit message
  or PR description.
- Commented-out code and debugging leftovers (`print`, `breakpoint()`, stray `TODO`s).

## Tests

Add a test when it guards behaviour a future change could plausibly break and its failure would
tell the reader something useful. Don't commit tests that:

- Assert a constant equals itself, or that a mock returns what it was told to.
- Restate the implementation or pin down internals rather than behaviour.
- Are near-copies with trivially different inputs. Use one parametrised test.
- Test library or language behaviour rather than holosoma's code.
- Were one-off reproductions or sanity checks used while developing.

Prefer a few tests at the boundary that matters over many at every layer.

## Leave nothing orphaned

When a change removes or replaces the last caller of something, delete that too: functions,
classes, config fields and presets, registry entries, CLI flags, test helpers and fixtures, assets
and the docs that describe them. Search the whole repo, and count indirect use (registry names,
string or `getattr` lookups, entry points, config-driven instantiation) as a reference. Repeat,
since deleting one thing can orphan what it called. Public interfaces that extension packages may
rely on need a deprecation decision rather than silent deletion. Also delete new code that nothing
calls.

## Before you push

Run what CI runs (`.github/workflows/static-checks.yaml`), in the MuJoCo environment
(`source scripts/source_mujoco_setup.sh`), on your branch merged with the latest `main`:

```bash
pre-commit run --files <changed files>
mypy .
```

`mypy .` covers the whole tree, tests included, and only runs in CI, not in the hooks. Then run the
tests for the packages you touched (see `tests/ci/`). If a check fails on code you did not change,
report it rather than widening your diff to fix it.

## Reviewing a contribution

Assume the author knows their research well and the codebase less well. Review against the sections
above, ranking duplication, core bloat and orphaned code above style, and don't flag what the
pre-commit hooks already enforce. Name the existing code or extension point to use instead, with
`file:line`. Close with a verdict: belongs in core as is, needs reshaping (and roughly how), or would
be better as an extension package. Review comments are public: keep them specific, polite and about
the code.
