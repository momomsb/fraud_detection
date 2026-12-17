import numpy as np
import pandas as pd

from fraud_detection.monitoring.drift import drift_report, psi_categorical, psi_numeric


def test_psi_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    a, b = pd.Series(rng.normal(size=20_000)), pd.Series(rng.normal(size=20_000))
    assert psi_numeric(a, b) < 0.01


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    a, b = pd.Series(rng.normal(size=20_000)), pd.Series(rng.normal(1.0, size=20_000))
    assert psi_numeric(a, b) > 0.25


def test_psi_categorical_detects_new_mix():
    a = pd.Series(["x"] * 900 + ["y"] * 100)
    b = pd.Series(["x"] * 300 + ["y"] * 700)
    assert psi_categorical(a, b) > 0.25


def test_drift_report_flags_shifted_feature(params, splits, trained):
    pipeline, _ = trained
    ref, cur = splits["train"], splits["test"].copy()
    cur["credit_risk_score"] = cur["credit_risk_score"] + 150
    report = drift_report(params, ref, cur, pipeline)
    assert report["features"]["credit_risk_score"]["status"] == "alert"
    assert report["summary"]["drift_detected"]
    assert "prediction" in report
