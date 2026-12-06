# Reasoning trail

This isn't user-facing documentation (that's the README) - it's a record
of the judgment calls made while building this, including the ones that
turned out wrong, so a reviewer can see the path, not just the result.

## Decisions worth reviewing

**Branching the parser on string shape (`[` present or not), not on
XGBoost version number.** Considered a version lookup table
(`if xgb.__version__ >= "2.0": ...`) first. Rejected it because version
numbers are a proxy for the thing that actually matters (the string's
shape), and proxies drift - exactly what happened to every other tool in
this space with `base_score` itself. Verified the shape-based branch
against two real installs (1.6.2, 3.4.1) rather than assuming it
generalizes; it held for both, but see "not verified yet" below.

**Scoping out LightGBM/CatBoost rather than generalizing immediately.**
Tempting to write one "gradient boosting intercept extractor" covering all
three. Didn't, because I have zero evidence LightGBM/CatBoost have the
*same* failure mode - generalizing before checking that would be
assuming, not verifying, the exact mistake this whole process was trying
to avoid.

**Using `get_dump()` text parsing in the demo instead of XGBoost's own
`predict(output_margin=True)`.** The first version of the demo used
`output_margin=True` as the "naive buggy" baseline, assuming it excludes
`base_score`. It didn't, on the installed version - the assumption was
wrong, caught when the demo's own assertion failed. Rewrote it to parse
`get_dump()` directly, which is also more honest, since that's what
micromlgen/m2cgen actually do.

**Not loosening the equivalence tolerance when the demo showed a 0.47
mismatch on one row.** Could have just widened `rtol`/`atol` until the
test passed. Didn't, because that would hide a real finding instead of
explaining it. Traced it instead (see README "Known limitations") and
confirmed it's a different, already-named issue (threshold precision),
not a `base_score` bug. The distinction matters: if I'd loosened the
tolerance blindly, a genuine future `base_score` regression could slip
through undetected.

**Publishing a correction (Step 17) instead of quietly narrowing scope.**
Could have just edited the README's claims down without saying why.
Chose to leave the old, broader claim visible with a dated correction
above it, naming exactly what was found (`xgb2code`, `treelite`) and why
it changed the scope - on the theory that the correction is more valuable
evidence of judgment than a clean-looking README that never admits the
first framing was too broad.

**Adding `describe_base_score()` and `report()` as new functions, rather
than changing what `get_base_score()`/`check_equivalence()` return.**
Could have added a `verbose=True` flag to the existing functions instead.
Didn't, because that would silently change the return type of an
already-tested, already-used function depending on a flag - a classic way
to break an existing caller. Two small new functions, sharing the
internal `_get_base_score_with_source()` helper so the logic can't drift
apart, keeps v0.1's contract untouched while still answering the real
gaps found in `DECISIONS.md`'s own "not verified yet" list (provenance of
a value; locating a mismatch without an ad hoc debug script).

## Not verified yet (stated plainly, not buried)

- **Versions between 1.6.2 and 3.4.1 are untested.** The shape-based
  parser *should* generalize across 2.0.x/2.1.x/3.0.x, but "should" is
  doing real work in that sentence - nobody has run it against those
  versions. This is the single biggest unverified claim in the project.
- **The Medium-post-referenced GitHub issue about `get_basescore()`
  failing in some case was never actually read** (Step 15 surfaced it,
  then the conversation moved to Step 16/17 before it was chased down).
  It's a named, open loose end, not a resolved one - there may be a case
  where `save_config()` itself doesn't contain what this code assumes.
- **Whether LightGBM/CatBoost have an analogous bug is unknown**, not
  "no" - genuinely not investigated, and the README should not be read as
  implying they're fine.
- **The `intercept_` fast-path (XGBoost >= 2.1) has only been exercised
  on 3.4.1.** It's not confirmed on, say, 2.1.0 specifically - plausible
  it works identically, but that's an inference, not a test result.
- **No real microcontroller was used anywhere in this project.** Every
  claim about "the embedded/microcontroller niche" is argued from reading
  emlearn's docs and source, not from flashing a board and measuring
  anything. The pivot in Step 17 redirects toward that niche without yet
  having touched it directly - worth flagging before anyone treats that
  redirection as more validated than it is.
- **`check_equivalence()`'s tolerance defaults (`rtol=1e-4, atol=1e-6`)
  were chosen by feel, not derived from anything** - no analysis of what
  tolerance is actually appropriate for, say, int8-quantized downstream
  inference versus float32 C code.

## What would change this project's direction, if checked next

Reading the unread GitHub issue (above) and testing against one more
XGBoost version (ideally 2.1.0, to isolate the `intercept_` introduction
point precisely) are the two highest-value next actions - both cheap,
both capable of invalidating a current assumption rather than just adding
polish.
