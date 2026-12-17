import numpy as np
import pandas as pd

from fraud_detection.evaluate import evaluate
from fraud_detection.features import NegativeToNaN
from fraud_detection.metrics import fpr_by_group, threshold_at_fpr, threshold_metrics, tpr_at_fpr


def test_negative_to_nan():
    df = pd.DataFrame({"a": [-1, 0, 5], "b": [-1, 2, 3]})
    out = NegativeToNaN(["a"]).fit(df).transform(df)
    assert np.isnan(out.loc[0, "a"]) and out.loc[1, "a"] == 0
    assert out.loc[0, "b"] == -1  # colonne non listée : inchangée


def test_threshold_respects_target_fpr():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    scores = rng.random(5000) + 0.5 * y
    thr = threshold_at_fpr(y, scores, 0.05)
    assert threshold_metrics(y, scores, thr)["fpr"] <= 0.05 + 1e-9
    assert 0 < tpr_at_fpr(y, scores, 0.05) <= 1


def test_fpr_ratio_is_one_when_groups_identical():
    y = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.9, 0.1, 0.9, 0.1, 0.9, 0.9])
    groups = np.array(["a", "a", "b", "b", "a", "b"])
    assert fpr_by_group(y, scores, groups, 0.5)["fpr_ratio"] == 1.0


def test_model_learns_signal(trained):
    _, info = trained
    assert info["valid_metrics"]["roc_auc"] > 0.75


def test_model_handles_missing_and_unknown_values(trained, splits):
    pipeline, _ = trained
    X = splits["test"].drop(columns=["fraud_bool"]).head(5).copy()
    X.loc[X.index[0], "bank_months_count"] = -1
    X.loc[X.index[1], "device_os"] = "android"  # catégorie jamais vue
    scores = pipeline.predict_proba(X)[:, 1]
    assert np.all((scores >= 0) & (scores <= 1))


def test_evaluate_outputs(params, trained, splits):
    pipeline, info = trained
    results = evaluate(params, pipeline, splits["test"], info["threshold"])
    assert {"roc_auc", "pr_auc", "tpr_at_5pct_fpr", "fpr"} <= set(results["test"])
    assert 0 <= results["fairness"]["fpr_ratio"] <= 1
    assert results["by_month"]
