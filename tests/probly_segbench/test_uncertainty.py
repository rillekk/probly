from __future__ import annotations

import numpy as np
import pytest

from probly_segbench.evaluation.uncertainty import (
    SegmentScores,
    evaluate_calibration,
    evaluate_error_detection,
    evaluate_ood_detection,
    evaluate_selective_prediction,
    evaluate_uncertainty,
)

CORRECT = np.array([1, 1, 1, 1, 0, 0, 1, 0])


def test_perfect_ranking():
    uncertainty = 1.0 - CORRECT + 0.01 * np.arange(8)
    result = evaluate_error_detection(uncertainty, CORRECT)
    assert result["auroc"].value == pytest.approx(1.0)
    assert result["auprc"].value == pytest.approx(1.0)
    sp = evaluate_selective_prediction(uncertainty, CORRECT, n_bins=8)
    assert sp["aurc"].value == pytest.approx(sp["oracle_aurc"].value)


def test_inverted_ranking_is_worst():
    uncertainty = CORRECT.astype(float)
    assert evaluate_error_detection(uncertainty, CORRECT)["auroc"].value == pytest.approx(0.0)
    sp = evaluate_selective_prediction(uncertainty, CORRECT, n_bins=8)
    assert sp["aurc"].value > sp["random_aurc"].value


def test_constant_scores_give_chance_auroc():
    result = evaluate_error_detection(np.full(8, 0.3), CORRECT)
    assert result["auroc"].value == pytest.approx(0.5)


def test_random_scores_near_chance():
    rng = np.random.default_rng(0)
    correct = (rng.random(4000) < 0.7).astype(int)
    result = evaluate_error_detection(rng.random(4000), correct)
    assert result["auroc"].value == pytest.approx(0.5, abs=0.03)
    assert result["auprc"].value == pytest.approx(result["error_rate"].value, abs=0.03)


@pytest.mark.parametrize("correct", [np.ones(5, int), np.zeros(5, int)])
def test_single_class_is_undefined_not_perfect(correct):
    result = evaluate_error_detection(np.linspace(0, 1, 5), correct)
    assert result["auroc"].status == "undefined"
    assert result["auroc"].value is None


def test_missing_scores_are_not_available():
    assert evaluate_error_detection(None, CORRECT)["auroc"].status == "not_available"
    assert evaluate_calibration(None, CORRECT)["brier"].status == "not_available"


def test_perfect_calibration():
    rng = np.random.default_rng(1)
    confidence = rng.random(20000)
    correct = (rng.random(20000) < confidence).astype(int)
    cal = evaluate_calibration(confidence, correct, num_bins=10)
    assert cal["ece"].value < 0.02
    assert cal["brier"].value == pytest.approx(np.mean((confidence - correct) ** 2))


def test_overconfidence_detected():
    confidence = np.full(1000, 0.95)
    correct = np.r_[np.ones(500, int), np.zeros(500, int)]
    cal = evaluate_calibration(confidence, correct, num_bins=10)
    assert cal["ece"].value == pytest.approx(0.45)
    assert cal["brier"].value == pytest.approx(0.5 * 0.05**2 + 0.5 * 0.95**2)
    assert sum(b["count"] for b in cal["reliability"]) == 1000


def test_extreme_confidences_have_finite_nll():
    cal = evaluate_calibration(np.array([0.0, 1.0]), np.array([1, 0]))
    assert np.isfinite(cal["nll"].value)


def test_non_finite_scores_are_excluded_with_warning():
    table = SegmentScores(
        correct=CORRECT,
        confidence=np.r_[np.full(7, 0.5), np.nan],
        uncertainty=np.r_[np.full(7, 0.5), np.inf],
        components={},
    )
    summary = evaluate_uncertainty(table, 5, 5)
    assert len(summary.warnings) == 2
    assert summary.error_detection["primary"]["auroc"].is_ok


def test_selective_prediction_direction():
    # Rejecting the most uncertain segment (the only error) yields zero risk afterwards.
    correct = np.array([1, 1, 1, 0])
    sp = evaluate_selective_prediction(np.array([0.1, 0.2, 0.3, 0.9]), correct, n_bins=4)
    assert sp["curve"]["risk"][0] == pytest.approx(0.25)
    assert sp["curve"]["risk"][1] == pytest.approx(0.0)
    assert sp["curve"]["coverage"][0] == 1.0


def test_ood_detection():
    result = evaluate_ood_detection(np.array([0.1, 0.2, 0.3]), np.array([0.8, 0.9]), "image")
    assert result["auroc"].value == pytest.approx(1.0)
    assert result["level"] == "image"
    assert evaluate_ood_detection(np.array([]), np.array([1.0]), "image")["auroc"].status == "undefined"
