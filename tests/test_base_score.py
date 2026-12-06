"""
Real tests against a real trained model and the real, installed XGBoost
version - not mocks. Per Step 14, this is the evidence that matters more
than README claims.
"""

import json

import numpy as np
import pytest
import xgboost as xgb
from sklearn.datasets import load_breast_cancer, load_diabetes

import xgboost_compat
from xgboost_compat import (
    UnsupportedVersionError,
    _parse_base_score_string,
    check_equivalence,
    describe_base_score,
    get_base_score,
    report,
)


# ---------------------------------------------------------------------------
# Fixtures: real data, real models (no synthetic/random toy numbers)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def binary_clf():
    X, y = load_breast_cancer(return_X_y=True)
    clf = xgb.XGBClassifier(n_estimators=10, max_depth=3)
    clf.fit(X, y)
    return clf, X, y


@pytest.fixture(scope="module")
def regressor():
    X, y = load_diabetes(return_X_y=True)
    reg = xgb.XGBRegressor(n_estimators=10, max_depth=3)
    reg.fit(X, y)
    return reg, X, y


# ---------------------------------------------------------------------------
# Unit tests: the string parser in isolation (fast, no model training)
# ---------------------------------------------------------------------------

def test_parse_scalar_string_no_brackets():
    # Verified real shape from xgboost 1.6.2's save_config() output.
    assert _parse_base_score_string("5E-1") == [0.5]


def test_parse_bracketed_single_value():
    # Verified real shape from xgboost 3.4.1's save_config() output.
    assert _parse_base_score_string("[6.274165E-1]") == pytest.approx([0.6274165])


def test_parse_bracketed_multi_value():
    assert _parse_base_score_string("[0.1,0.2,0.3]") == pytest.approx([0.1, 0.2, 0.3])


def test_parse_garbage_raises():
    with pytest.raises(UnsupportedVersionError):
        _parse_base_score_string("not_a_number")


def test_parse_empty_brackets_raises():
    with pytest.raises(UnsupportedVersionError):
        _parse_base_score_string("[]")


# ---------------------------------------------------------------------------
# Integration tests: get_base_score against a REAL trained model on the
# ACTUAL installed xgboost version
# ---------------------------------------------------------------------------

def test_get_base_score_returns_list_of_floats(binary_clf):
    clf, X, y = binary_clf
    result = get_base_score(clf)
    assert isinstance(result, list)
    assert len(result) >= 1
    assert all(isinstance(v, float) for v in result)


def test_get_base_score_matches_save_config_ground_truth(binary_clf):
    """
    Don't trust our own parser blindly - independently re-derive the
    expected value straight from save_config() in the test itself, and
    assert our function's output matches it. This is the actual proof,
    not just "it didn't crash".
    """
    clf, X, y = binary_clf
    booster = clf.get_booster()
    cfg = json.loads(booster.save_config())
    raw = cfg["learner"]["learner_model_param"]["base_score"]
    expected = _parse_base_score_string(raw)

    result = get_base_score(clf)
    assert result == pytest.approx(expected)


def test_get_base_score_works_for_regressor(regressor):
    reg, X, y = regressor
    result = get_base_score(reg)
    assert isinstance(result, list)
    assert len(result) >= 1


def test_get_base_score_raises_on_non_xgboost_object():
    class NotAModel:
        pass

    with pytest.raises(UnsupportedVersionError):
        get_base_score(NotAModel())


# ---------------------------------------------------------------------------
# check_equivalence: prove it correctly detects BOTH a match and a mismatch
# ---------------------------------------------------------------------------

def test_check_equivalence_detects_a_true_match(binary_clf):
    clf, X, y = binary_clf

    # The "external implementation" here is just the model's own
    # predict_proba - trivially, this must match itself exactly.
    result = check_equivalence(clf, clf.predict_proba, X)

    assert result["matches"] is True
    assert result["max_abs_diff"] < 1e-6
    assert result["n_rows_checked"] == X.shape[0]


def test_check_equivalence_detects_a_real_mismatch(binary_clf):
    clf, X, y = binary_clf

    def broken_predict_fn(X):
        # Deliberately wrong: drop the base_score contribution entirely,
        # simulating exactly the class of bug this whole project targets.
        proba = clf.predict_proba(X)
        return proba + 0.3  # introduce an obvious, detectable offset

    result = check_equivalence(clf, broken_predict_fn, X)

    assert result["matches"] is False
    assert result["max_abs_diff"] > 0.1


def test_check_equivalence_raises_on_shape_mismatch(binary_clf):
    clf, X, y = binary_clf

    def wrong_shape_fn(X):
        return np.zeros((X.shape[0], 1))  # wrong number of columns

    with pytest.raises(ValueError):
        check_equivalence(clf, wrong_shape_fn, X)


# ---------------------------------------------------------------------------
# describe_base_score: provenance (which code path, which xgboost version)
# ---------------------------------------------------------------------------

def test_describe_base_score_has_expected_keys(binary_clf):
    clf, X, y = binary_clf
    info = describe_base_score(clf)

    assert set(info.keys()) == {"value", "source", "xgboost_version"}
    assert info["value"] == pytest.approx(get_base_score(clf))
    assert info["source"] in ("intercept_", "save_config")
    assert isinstance(info["xgboost_version"], str) and info["xgboost_version"]


def test_describe_base_score_source_matches_installed_capability(binary_clf):
    """
    Don't just check the field exists - check it's telling the truth: if
    this xgboost build exposes intercept_, that must be the reported
    source (the fast path is tried first, per get_base_score's own
    docstring), not the save_config fallback.
    """
    clf, X, y = binary_clf
    info = describe_base_score(clf)

    if getattr(clf, "intercept_", None) is not None:
        assert info["source"] == "intercept_"
    else:
        assert info["source"] == "save_config"


def test_describe_base_score_raises_on_non_xgboost_object():
    class NotAModel:
        pass

    with pytest.raises(UnsupportedVersionError):
        describe_base_score(NotAModel())


# ---------------------------------------------------------------------------
# report: human-readable equivalence report, including per-row mismatch info
# ---------------------------------------------------------------------------

def test_report_on_a_true_match_shows_100_percent(binary_clf):
    clf, X, y = binary_clf
    text = report(clf, clf.predict_proba, X)

    assert "rows mismatching: 0" in text
    assert "100.0%" in text
    # No per-row breakdown section when nothing mismatches.
    assert "worst rows" not in text


def test_report_on_a_mismatch_lists_the_offending_rows(binary_clf):
    clf, X, y = binary_clf

    def broken_predict_fn(X):
        proba = clf.predict_proba(X).copy()
        proba[0] += 0.3  # corrupt exactly one row, deterministically
        return proba

    text = report(clf, broken_predict_fn, X)

    assert "rows mismatching: 1" in text
    assert "worst rows" in text
    assert "[0]:" in text  # the corrupted row's index must be named


def test_report_raises_on_shape_mismatch(binary_clf):
    clf, X, y = binary_clf

    def wrong_shape_fn(X):
        return np.zeros((X.shape[0], 1))

    with pytest.raises(ValueError):
        report(clf, wrong_shape_fn, X)


def test_report_works_for_regressor(regressor):
    reg, X, y = regressor
    text = report(reg, reg.predict, X)

    assert "rows mismatching: 0" in text
