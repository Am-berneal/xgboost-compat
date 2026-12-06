<p align="center">
  <img src="assets/logo-wordmark.png" alt="xgboost-compat" width="420">
</p>

<p align="center">
  Catch XGBoost's version-breaking <code>base_score</code> changes before your
  from-scratch or generated inference code ships with a silent bug.
</p>

<p align="center">
  <a href="DECISIONS.md">Reasoning trail</a> ·
  <a href="demo.py">Example</a> ·
  <a href="#known-limitations-explicit-scope-boundary-for-v01">Known limitations</a>
</p>

<p align="center">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-blue.svg">
  <img alt="python" src="https://img.shields.io/badge/python-3.8%2B-blue.svg">
  <img alt="xgboost" src="https://img.shields.io/badge/xgboost-1.6%20--%203.4-blue.svg">
  <img alt="tests" src="https://img.shields.io/badge/tests-19%20passing-brightgreen.svg">
</p>

# xgboost-compat

A version-robust way to extract the fitted `base_score`/intercept from a
trained XGBoost model, plus a small equivalence checker for verifying that
a from-scratch re-implementation of inference (hand-rolled or generated
C/Python code, e.g. for deploying to a microcontroller) numerically
matches the original model.

## Project status

Actively maintained as a solo, scoped open-source project - not backed by
a team or company. The core API (`get_base_score`, `check_equivalence`,
`describe_base_score`, `report`) is stable and covered by passing tests;
see "Known limitations" below for exactly what is and isn't covered, and
`DECISIONS.md` for the reasoning behind every non-obvious choice,
including a public correction of the project's original, overbroad scope
claim. Nothing here is hidden behind "it works, trust me" - both files
name what's unverified as plainly as what's done.

## Contents

- [Correction / pivot](#correction--pivot-dec-2026---read-this-before-the-rest)
- [v0.2 additions](#v02-two-small-scoped-additions-on-top-of-v01)
- [Why this exists](#why-this-exists-narrowed-claim)
- [Install](#install)
- [Usage](#usage)
- [What's actually verified](#whats-actually-verified-not-just-asserted)
- [Known limitations](#known-limitations-explicit-scope-boundary-for-v01)
- [Environment & testing scope](#environment--testing-scope-explicit-not-left-for-you-to-discover)
- [Research background](#research-background)
- [Project history](#project-history)
- [Roadmap](#roadmap)
- [FAQ](#faq)
- [Contributing](#contributing)
- [Project structure](#project-structure)
- [Acknowledgements](#acknowledgements)
- [Related Resources](#related-resources)
- [Useful Links](#useful-links)
- [Support this project](#support-this-project)
- [License](#license)

## Correction / pivot (Dec 2026) - read this before the rest

The original framing of this project claimed to fill an unclaimed gap
across the whole "sklearn/XGBoost -> C export" ecosystem (micromlgen,
m2cgen). Further searching after v0.1 was built turned up two things that
make that claim too broad, and I'd rather say so than let it stand:

1. **`maxmind/xgb2code` already merged a fix for the same bug class**
   (base_score + per-objective sigmoid handling) in June 2026. If you need
   this for general-purpose code generation, check that project first.
2. **`treelite`/`tl2cgen`** (maintained by the same DMLC org as XGBoost
   itself) already handles XGBoost model loading, including base_score,
   robustly, for compiling tree models to C for server/desktop use. It is
   the better choice for anyone not specifically targeting constrained
   microcontroller hardware.

**What's left that's still genuinely uncovered**, and where this project's
effort is now aimed:

- Neither `xgb2code` nor `treelite`/`tl2cgen` target the no-libc,
  8-bit/16-bit-microcontroller niche that `emlearn` and the (now archived)
  `micromlgen` actually serve - that's a real gap, specific to embedded
  deployment, not general-purpose code generation.
- Within that niche specifically, `emlearn`'s own tree-conversion path
  (`trees.py`) already supports `dtype='int8'`/`'int16'` quantized output,
  but its neural-net path (`net.py` / `convert_sklearn_mlp`) does not yet
  have the equivalent - confirmed by tracing `emlearn.convert()`'s actual
  dispatch code, not just its docs. That gap - porting the existing,
  working `dtype` mechanism from `trees.py` to `net.py` - is the next real
  target, not a rebuild of what `xgb2code`/`treelite` already do well.
- This module's `get_base_score()`/`check_equivalence()` remain useful as
  a small, independently-tested building block for that embedded-specific
  work (or for anyone else building a microcontroller-targeted exporter),
  just not as a general replacement for treelite.

## v0.2: two small, scoped additions on top of v0.1

v0.1 shipped with `get_base_score()` and `check_equivalence()` only. Two
things were added afterward, each motivated by a real gap found while
using v0.1 itself, not by feature creep:

- **`describe_base_score(model)`** - returns the same value as
  `get_base_score()`, plus which code path produced it (`"intercept_"` vs
  `"save_config"`) and the installed `xgboost.__version__`. Motivation:
  a bug report that just says "I got the wrong number" is useless without
  knowing which extraction path ran and on which version - this was
  previously something you'd have to ask the reporter to reconstruct by
  hand.
- **`report(model, predict_fn, X)`** - a human-readable equivalence
  report built on the same comparison as `check_equivalence()`, but naming
  *which* rows mismatch and by how much, not just whether the batch as a
  whole passed. This is the tool that should have existed during the
  original debugging session in `demo.py`: finding that row 44 was the one
  float32-boundary mismatch out of 171 took an ad hoc debug script at the
  time; `report()` now surfaces that in one call.

Neither of these touches the core extraction logic - `get_base_score()`
and `check_equivalence()` are unchanged and still have their original
tests passing.

## Why this exists (narrowed claim)

XGBoost has changed how `base_score` is stored and estimated across at
least four releases (1.x -> 2.0 -> 2.1 -> 3.1). This module provides a
version-robust way to extract it (tested against two real, separately
installed XGBoost versions, not just read from changelogs), plus an
automated equivalence check between a Python model and any hand-rolled or
generated inference code - aimed specifically at the embedded/
microcontroller export niche described above, not as a general-purpose
competitor to `treelite`/`tl2cgen` or `xgb2code`.

## Install

```
pip install -e ".[test]"
```

## Usage

```python
from xgboost_compat import get_base_score, describe_base_score, check_equivalence, report

base_score = get_base_score(my_xgb_model)  # -> list[float], always

info = describe_base_score(my_xgb_model)
# {"value": [...], "source": "intercept_" | "save_config", "xgboost_version": "3.4.1"}

result = check_equivalence(my_xgb_model, my_generated_predict_fn, X_validation)
# {"matches": bool, "max_abs_diff": float, "n_rows_checked": int}

print(report(my_xgb_model, my_generated_predict_fn, X_validation))
# xgboost_compat equivalence report
# ==================================
# rows checked:     171
# rows matching:    170 (99.4%)
# rows mismatching: 1
# max abs diff:     0.0308622
# tolerance:        rtol=0.0001, atol=1e-06
#
# worst rows (index: max abs diff), up to 5 shown:
#   [44]: 0.0308622
```

Run `python3 demo.py` for a full worked example: it deliberately
reproduces the "forgot base_score" bug class in a from-scratch
reimplementation (parsing `get_booster().get_dump()` directly, the same
way m2cgen/micromlgen generate code), shows `check_equivalence` catching
it, then shows the fix - including the real `report()` output above,
which names the exact row that hits the float32-threshold limitation
described below.

## What's actually verified (not just asserted)

- 19 passing tests (`pytest tests/ -v`), including one that independently
  re-derives the expected `base_score` from `save_config()` inside the
  test itself, rather than trusting the function under test, and seven
  covering the v0.2 additions (`describe_base_score`, `report`)
  specifically.
- `get_base_score()` tested against two real, separately-installed XGBoost
  versions: 1.6.2 (via an isolated venv) and 3.4.1 - not just one version,
  and not just from reading changelogs.
- An end-to-end demo that reproduces the actual bug class on 171 real
  held-out rows of `load_breast_cancer`, not synthetic data, and that
  `report()` correctly names the single real mismatching row (`[44]`) out
  of those 171.

## Known limitations (explicit scope boundary for v0.1)

- **Native `Booster`-only models are not supported** - only the sklearn
  wrapper (`XGBClassifier`/`XGBRegressor`), which must expose
  `get_booster()`. Closing this is real future work, not done here.
- **Float32 split-threshold precision is a separate, unfixed issue.**
  While building the demo, one row out of 171 test rows mismatched by
  ~0.47 in margin space even with `base_score` extracted correctly. Root
  cause (confirmed by tracing the tree): `get_dump()`'s text format prints
  thresholds like `115.0` or `0.135700002`, which can differ
  infinitesimally from the real internal float32 value. When a row's
  feature value lands almost exactly on that boundary, the printed/rounded
  threshold sends it down the wrong branch of the tree entirely. This is
  the same class of issue documented independently for other GBM tools
  (see tidypredict's "Float precision at split boundaries"). `get_base_score()`
  and `check_equivalence()` are not responsible for fixing this - the
  checker's job is to catch it, which it does.
- **LightGBM/CatBoost are not supported.** Only XGBoost, because that's
  the one with a documented, version-specific `base_score` breakage.
  Extending to other boosters is a later decision, made only after
  checking whether they have the *same* failure mode.
- **Versions between 1.6.2 and 3.4.1 are not individually tested in CI**
  (no CI matrix yet) - the parser branches on the *shape* of the
  `save_config()` string (bracketed vs. not) rather than on version
  number, which should generalize, but this is not yet proven across the
  full range.
- Unsupported XGBoost versions raise `UnsupportedVersionError` with the
  raw string that failed to parse, rather than silently returning a wrong
  number.

## Environment & testing scope (explicit, not left for you to discover)

Everything in this project was run in a single Linux container (this
development sandbox), as root, on Python 3.13.18, in one session. None of
the following have been tested, and none should be assumed to work:

- **No other OS.** Never run on Windows or macOS. The `pkg_resources`
  issue hit while testing XGBoost 1.6.2 (see `DECISIONS.md`) suggests
  environment-level surprises are real, not hypothetical, on this stack.
- **No non-root / standard virtualenv install path for the main package.**
  Only the old-XGBoost compatibility check used an isolated venv; the
  primary package was installed with `pip install --break-system-packages`
  as root throughout. A normal `python -m venv` + non-root install was
  verified to *import* correctly (see "clean install" check) but the full
  test suite was not re-run in that configuration.
- **No CI pipeline exists.** The "tested against 1.6.2 and 3.4.1" claim
  means: run once, manually, by one person, in one container, this
  session. It is not automated or reproducible by anyone else yet.
- **The missing-value (`NaN`) branch in `demo.py`'s tree-walking code has
  zero test coverage - confirmed, not assumed.** Checked directly:
  `load_breast_cancer` contains no missing values at all
  (`np.isnan(X).any()` is `False`), so the `if np.isnan(value):` branch in
  `eval_tree()` has never actually executed. If real-world data with
  missing values hits this code path, it is unverified.
- **No multi-class model has been run end-to-end.** The 3.1+ "vector"
  `base_score` shape is covered by a unit test on a hand-written string
  (`test_parse_bracketed_multi_value`), but no actual multi-class
  `XGBClassifier` was trained and pushed through `get_base_score()` or
  `check_equivalence()` together. The string-parsing logic is tested; the
  integration is not.
- **No real-world/production dataset.** Only `load_breast_cancer` (569
  rows, 30 features, no missing values, no categorical features) and
  `load_diabetes`. Nothing resembling production scale, class imbalance,
  or data quality issues.
- **No actual microcontroller or embedded hardware anywhere in this
  project**, despite Step 17's pivot toward "the embedded niche" as the
  genuinely uncovered piece of future work. That redirection is argued
  from reading emlearn's source and docs, not from flashing a board.
- **`check_equivalence()`'s default tolerances (`rtol=1e-4`, `atol=1e-6`)
  are not derived from anything** - chosen by feel, not validated against
  what tolerance actually matters for, e.g., int8-quantized deployment.

See `DECISIONS.md` for the reasoning behind specific design choices and a
second, partially-overlapping list of open questions - that file focuses
on judgment calls made *despite* uncertainty; this section focuses on
what infrastructure and environments were simply never exercised.

## Research background

This module's scope was arrived at through a structured search of real
GitHub issues, PR history, maintainer roadmaps, and actual code tracing
across `micromlgen` (now archived), `m2cgen`, `emlearn`, `sklearn-porter`,
and XGBoost's own release notes - not guessed at from first principles.
Happy to share the full research notes if useful.

## Project history

- **v0.1** - `get_base_score()` and `check_equivalence()`, built and tested
  against two real XGBoost versions, after researching real issues/PRs
  across the embedded-export ecosystem (see "Research background" above).
- **Correction (Dec 2026)** - found `xgb2code` and `treelite`/`tl2cgen`
  already covered the general case; publicly narrowed the project's scope
  to the microcontroller-specific niche instead of shipping something
  redundant (see "Correction / pivot" above).
- **v0.2** - added `describe_base_score()` (provenance: which code path,
  which xgboost version) and `report()` (human-readable, per-row
  equivalence breakdown), each motivated by a real gap found while using
  v0.1 itself.

For the full decision-by-decision reasoning, including what turned out
wrong along the way, see [`DECISIONS.md`](DECISIONS.md).

## Roadmap

- [x] v0.1 - version-robust `base_score` extraction (`get_base_score`) and
  an equivalence checker (`check_equivalence`)
- [x] Public correction after finding `xgb2code`/`treelite` already solve
  the general case; scope narrowed to the embedded/microcontroller niche
- [x] v0.2 - provenance (`describe_base_score`) and a per-row equivalence
  report (`report`)
- [ ] Read the GitHub issue referenced by the Medium post about
  `get_basescore()` failing (named, unresolved - see `DECISIONS.md`)
- [ ] Test against XGBoost 2.1.0 specifically, to pin down exactly where
  the `intercept_` accessor starts working
- [ ] Port `emlearn`'s existing `dtype='int8'`/`'int16'` mechanism from
  `trees.py` to `net.py` - the specific, confirmed gap this project's
  scope points toward (see "Correction / pivot")
- [ ] Run against real microcontroller hardware at least once - currently
  zero hardware has touched this project, despite the embedded-niche
  framing
- [ ] Native `Booster`-only model support (currently only the sklearn
  wrapper is supported)

Feature or scope requests are welcome through Issues.

## FAQ

**Does this fix the float32 split-threshold precision issue too?**
No. That's a separate, already-documented limitation (see "Known
limitations") - `check_equivalence()`/`report()` are built to *catch* it,
not fix it.

**Does this support LightGBM or CatBoost?**
Not yet, and not assumed to work. Extending to another booster is a
decision made only after confirming it has the *same* failure mode, not
before.

**Does this support the native `Booster` API, not just the sklearn
wrapper?**
Not in v0.1/v0.2 - `model.get_booster()` is required. See "Known
limitations".

**What XGBoost versions is this actually tested against?**
1.6.2 and 3.4.1, both empirically, not from reading changelogs. Versions
in between are expected to work (the parser branches on the config's
string shape, not the version number) but aren't yet covered by a version
matrix - see `DECISIONS.md`.

**Why not just use `treelite`/`tl2cgen` or `xgb2code`?**
For general-purpose server/desktop deployment, you probably should - see
"Correction / pivot" above. This project exists for the narrower, no-libc
microcontroller niche that those tools don't target.

## Contributing

Contributions are welcome. Given the project's deliberately narrow scope
(see "Known limitations"), opening an issue to discuss approach before a
large PR will save time on both sides. Areas where help is especially
valuable:

| Area | Description |
|---|---|
| Version coverage | Testing `get_base_score`/`describe_base_score` against XGBoost versions between 1.6.2 and 3.4.1 (e.g. 2.0.x, 2.1.0, 3.0.x) |
| Native Booster support | Extending beyond the sklearn wrapper (`XGBClassifier`/`XGBRegressor`) |
| LightGBM / CatBoost | Confirming whether either has an analogous `base_score`/intercept issue, before any code is written for them |
| Embedded niche | Porting `emlearn`'s `dtype='int8'` mechanism from `trees.py` to `net.py` |
| Hardware validation | Running the embedded-niche work on real microcontroller hardware at least once |
| Tests | Real, non-mocked tests following the pattern in `tests/test_base_score.py` - no synthetic ground truth; always re-derive expected values independently inside the test |

## Project structure

```
xgboost-compat/
├── src/
│   └── xgboost_compat/
│       └── __init__.py     get_base_score, describe_base_score, check_equivalence, report
├── tests/
│   └── test_base_score.py  19 tests, against real trained models, not mocks
├── demo.py                 end-to-end worked example, incl. the real bug class this project targets
├── DECISIONS.md            the reasoning trail: decisions worth reviewing, what's not verified yet
├── assets/                 logo
└── README.md
```

## Acknowledgements

This project exists because of real prior art, not in spite of it -
several of these are discussed directly in "Correction / pivot" above as
reasons the project's original scope was narrowed:

- **XGBoost** itself, and its `save_config()` mechanism, which is what
  makes version-robust extraction possible at all
- **`treelite`/`tl2cgen`** (DMLC) - the serious, general-purpose
  alternative for compiling tree models to C
- **`maxmind/xgb2code`** - independently fixed the same `base_score` bug
  class for general-purpose code generation
- **`emlearn`**, **`m2cgen`**, **`micromlgen`** (archived), and
  **`sklearn-porter`** - the embedded/C-export tools whose real issues and
  source code this project's scope was derived from, not guessed at

## Related Resources

Prior art and alternatives referenced throughout this README - worth
reading before deciding whether this project is the right tool for you,
or just useful reference material on the same problem:

- [XGBoost](https://github.com/dmlc/xgboost) - the library this project
  patches around, including its
  [release notes](https://github.com/dmlc/xgboost/releases) documenting
  the `base_score` changes across versions
- [treelite](https://github.com/dmlc/treelite) /
  [tl2cgen](https://github.com/dmlc/tl2cgen) (DMLC) - the serious,
  general-purpose alternative for compiling tree models to C
- [maxmind/xgb2code](https://github.com/maxmind/xgb2code) - independently
  fixed the same `base_score` bug class for general-purpose code
  generation
- [emlearn](https://github.com/emlearn/emlearn) - the embedded/
  microcontroller export library this project's next scope targets
- [m2cgen](https://github.com/BayesWitnesses/m2cgen) - generates
  inference code in multiple languages from trained models
- [micromlgen](https://github.com/eloquentarduino/micromlgen) - archived,
  but part of the original research this project's scope was drawn from
- [sklearn-porter](https://github.com/nok/sklearn-porter) - another
  sklearn-to-C/other-language exporter
- [tidypredict](https://github.com/tidymodels/tidypredict) -
  independently documents the float32 split-threshold precision issue
  referenced in "Known limitations"

## Useful Links

- [DECISIONS.md](DECISIONS.md) - the full reasoning trail: decisions
  worth reviewing, what's not verified yet
- [demo.py](demo.py) - end-to-end worked example, runnable as-is
- [tests/test_base_score.py](tests/test_base_score.py) - the 19 tests
  backing every claim made in this README
- [LICENSE](LICENSE) - MIT
- [Issues](https://github.com/Am-berneal/xgboost-compat/issues) - bug
  reports, version-compatibility reports, and scope/feature discussion

## Support this project

This is a small, solo-maintained library, so the usual lightweight things
help more than they would for a large project:

- ⭐ Star the repo if this saved you from the `base_score` bug it targets
- 🐛 Report a mismatch via Issues - ideally with the output of `report()`
  attached, since that's exactly the information needed to triage it
- 🛠️ Contributions are welcome; given the project's narrow, explicit scope
  (see "Known limitations"), opening an issue to discuss scope before a
  large PR will save both of us time
- 👀 Watch the repo if you're specifically tracking the embedded/
  microcontroller niche work described in "Correction / pivot" above

## License

MIT - see [`LICENSE`](LICENSE).
