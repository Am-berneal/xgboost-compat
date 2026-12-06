"""
xgboost_compat
==============

A small, version-robust way to extract the fitted ``base_score`` (intercept)
from a trained XGBoost model, plus a helper to verify that an external
re-implementation (e.g. hand-rolled or generated C/Python inference code)
numerically matches the original model.

Scope (v0.1) - see README for the full, explicit boundary:
    - Supports XGBClassifier / XGBRegressor (sklearn API). Native Booster-only
      models are NOT yet supported.
    - Tested against xgboost 1.6.2 and 3.4.1. Versions in between are
      expected to work (same save_config() mechanism) but are not yet
      covered by CI.
    - Does NOT attempt to fix floating-point threshold precision mismatches
      (float32 vs float64 split boundaries) - see README "Known limitations".
"""

from __future__ import annotations

import json
import re
from typing import List, Union

__version__ = "0.2.0"

__all__ = [
    "get_base_score",
    "describe_base_score",
    "UnsupportedVersionError",
    "check_equivalence",
    "report",
]


class UnsupportedVersionError(Exception):
    """Raised when the installed XGBoost's config shape can't be parsed."""


def _parse_base_score_string(raw: str) -> List[float]:
    """
    Parse the raw 'base_score' string found in XGBoost's save_config() JSON.

    Observed real-world shapes (verified empirically, not just from docs):
        - xgboost 1.6.2 (pre-2.0):  '5E-1'            -> scalar, no brackets
        - xgboost 3.4.1 (3.1+):     '[6.274165E-1]'    -> bracketed, 1+ values

    We branch on the *shape of the string* (presence of '[') rather than on
    the installed version number, per the Step 13 pivot decision: this is
    more robust than maintaining a version table, and was confirmed to work
    on both tested cases.
    """
    raw = raw.strip()
    if raw.startswith("["):
        inner = raw.strip("[]")
        parts = [p for p in inner.split(",") if p.strip() != ""]
        if not parts:
            raise UnsupportedVersionError(
                f"base_score string looked like a list but had no values: {raw!r}"
            )
        try:
            return [float(p) for p in parts]
        except ValueError as exc:
            raise UnsupportedVersionError(
                f"Could not parse base_score list entries from {raw!r}"
            ) from exc
    else:
        try:
            return [float(raw)]
        except ValueError as exc:
            raise UnsupportedVersionError(
                f"Could not parse scalar base_score from {raw!r}"
            ) from exc


def _get_base_score_with_source(model):
    """
    Internal: same logic as get_base_score(), but also returns which code
    path produced the value ("intercept_" or "save_config"). Factored out
    so get_base_score() and describe_base_score() can't drift apart.
    """
    # Fast path: xgboost >= 2.1 sklearn wrapper exposes a clean accessor.
    intercept = getattr(model, "intercept_", None)
    if intercept is not None:
        try:
            return [float(v) for v in intercept], "intercept_"
        except TypeError:
            return [float(intercept)], "intercept_"

    # Universal fallback: parse it out of the booster's own saved config.
    try:
        booster = model.get_booster()
    except AttributeError as exc:
        raise UnsupportedVersionError(
            "Model does not expose get_booster(); native Booster-only "
            "models are not yet supported in v0.1 (see README scope)."
        ) from exc

    try:
        cfg = json.loads(booster.save_config())
        raw = cfg["learner"]["learner_model_param"]["base_score"]
    except (KeyError, json.JSONDecodeError) as exc:
        raise UnsupportedVersionError(
            "Could not find learner.learner_model_param.base_score in "
            "save_config() output - this XGBoost version's config shape "
            "is not one we've tested against."
        ) from exc

    return _parse_base_score_string(raw), "save_config"


def get_base_score(model) -> List[float]:
    """
    Return the fitted base_score (intercept) of a trained XGBoost sklearn
    model (XGBClassifier or XGBRegressor), as a list of floats.

    A list is always returned (even for the single-value / binary case) so
    callers don't need two code paths for binary vs. multi-class models.

    Why not just read ``model.base_score`` or ``model.intercept_``?
        - ``model.base_score`` is the *constructor parameter* the user
          passed in (or None if they didn't set one) - it is NOT reliably
          the value actually used at fit time, on ANY tested version. This
          was the root cause behind several real bugs in other projects
          (see README "Background").
        - ``model.intercept_`` only exists on xgboost >= 2.1. It's the
          simplest path when available, so we use it first.
        - ``booster.save_config()`` is the one mechanism confirmed to work
          across every version we tested (1.6.2 through 3.4.1), so it's
          the universal fallback.

    See also ``describe_base_score()`` if you also want to know which of
    the two code paths above actually produced the value - useful when
    filing or triaging a bug report.
    """
    value, _source = _get_base_score_with_source(model)
    return value


def describe_base_score(model) -> dict:
    """
    Like get_base_score(), but returns provenance alongside the value:
    which extraction path was used, and the installed xgboost version.

    This exists because "what value did you get" is only half the
    information needed to debug a report from someone on a version we
    haven't tested - "which code path, on which xgboost version" is the
    other half, and previously had to be reconstructed by hand every time.

    Returns
    -------
    dict with keys:
        "value"            : List[float], same as get_base_score()
        "source"           : "intercept_" | "save_config"
        "xgboost_version"  : str, from xgboost.__version__
    """
    import xgboost

    value, source = _get_base_score_with_source(model)
    return {
        "value": value,
        "source": source,
        "xgboost_version": xgboost.__version__,
    }


def check_equivalence(
    model,
    predict_fn,
    X,
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> dict:
    """
    Verify that an external re-implementation of inference (``predict_fn``)
    matches the original fitted model's own predictions on real data.

    This is deliberately dumb and literal: it does NOT try to diagnose
    *why* a mismatch happened (e.g. base_score vs. float32 threshold
    precision, see README "Known limitations") - it only tells you whether
    one exists, on the actual rows you give it.

    Parameters
    ----------
    model : a fitted XGBClassifier or XGBRegressor
    predict_fn : callable, (X) -> array-like of the same shape as
        model.predict_proba(X) (classification) or model.predict(X)
        (regression). Pass in your generated/hand-rolled inference code here.
    X : array-like, real validation rows (not synthetic/random - see README)
    rtol, atol : passed straight to numpy.allclose

    Returns
    -------
    dict with keys: "matches" (bool), "max_abs_diff" (float),
    "n_rows_checked" (int)
    """
    import numpy as np

    if hasattr(model, "predict_proba"):
        reference = np.asarray(model.predict_proba(X))
    else:
        reference = np.asarray(model.predict(X))

    candidate = np.asarray(predict_fn(X))

    if candidate.shape != reference.shape:
        raise ValueError(
            f"Shape mismatch: predict_fn returned {candidate.shape}, "
            f"expected {reference.shape}"
        )

    diff = np.abs(reference - candidate)
    matches = bool(np.allclose(reference, candidate, rtol=rtol, atol=atol))

    return {
        "matches": matches,
        "max_abs_diff": float(diff.max()),
        "n_rows_checked": int(reference.shape[0]),
    }


def report(
    model,
    predict_fn,
    X,
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> str:
    """
    Human-readable equivalence report, built on the same comparison as
    check_equivalence() but surfacing *where* a mismatch happens, not just
    whether one exists.

    check_equivalence() answers "does this match, overall" - that's enough
    for an assertion in a test, but not enough to debug a real deployment:
    if 2 rows out of 10,000 mismatch, you need to know which 2 and by how
    much, not just that the batch as a whole failed np.allclose. This is
    also the shape of problem this project already hit for real (see
    demo.py / DECISIONS.md: one row out of 171 mismatched due to a
    float32 split-threshold boundary, not a base_score bug) - this
    function is what should have existed at the time to make that finding
    faster.

    Parameters
    ----------
    model, predict_fn, X, rtol, atol : same as check_equivalence()

    Returns
    -------
    str : a multi-line, printable report. Deliberately plain text (no
    dependency on a notebook, a plotting library, or a terminal that
    supports color) so it's just as usable in a CI log or a pasted GitHub
    comment as interactively.
    """
    import numpy as np

    if hasattr(model, "predict_proba"):
        reference = np.asarray(model.predict_proba(X))
    else:
        reference = np.asarray(model.predict(X))

    candidate = np.asarray(predict_fn(X))

    if candidate.shape != reference.shape:
        raise ValueError(
            f"Shape mismatch: predict_fn returned {candidate.shape}, "
            f"expected {reference.shape}"
        )

    # Flatten every row to 1-D so this works the same for a regressor's
    # (n,) output and a classifier's (n, n_classes) output.
    ref2d = reference.reshape(reference.shape[0], -1)
    cand2d = candidate.reshape(candidate.shape[0], -1)

    per_row_diff = np.abs(ref2d - cand2d).max(axis=1)
    per_row_ok = np.isclose(ref2d, cand2d, rtol=rtol, atol=atol).all(axis=1)

    n_total = ref2d.shape[0]
    n_match = int(per_row_ok.sum())
    n_mismatch = n_total - n_match

    lines = [
        "xgboost_compat equivalence report",
        "=" * 34,
        f"rows checked:     {n_total}",
        f"rows matching:    {n_match} ({100.0 * n_match / n_total:.1f}%)",
        f"rows mismatching: {n_mismatch}",
        f"max abs diff:     {float(per_row_diff.max()):.6g}",
        f"tolerance:        rtol={rtol}, atol={atol}",
    ]

    if n_mismatch:
        worst_order = np.argsort(-per_row_diff)
        lines.append("")
        lines.append("worst rows (index: max abs diff), up to 5 shown:")
        shown = 0
        for idx in worst_order:
            if per_row_ok[idx]:
                continue
            lines.append(f"  [{int(idx)}]: {float(per_row_diff[idx]):.6g}")
            shown += 1
            if shown >= 5:
                break

    return "\n".join(lines)
