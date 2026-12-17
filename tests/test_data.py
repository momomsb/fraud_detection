from fraud_detection.data.validate import validate
from fraud_detection.schema import ALL_COLUMNS


def test_synthetic_data_matches_schema(raw_df):
    assert list(raw_df.columns) == ALL_COLUMNS
    report = validate(raw_df)
    assert report["valid"], report["errors"]


def test_validation_catches_missing_column(raw_df):
    report = validate(raw_df.drop(columns=["income"]))
    assert not report["valid"]
    assert any("income" in e for e in report["errors"])


def test_validation_catches_out_of_range(raw_df):
    df = raw_df.copy()
    df.loc[0, "name_email_similarity"] = 3.0
    assert not validate(df)["valid"]


def test_validation_warns_on_unknown_category(raw_df):
    df = raw_df.copy()
    df.loc[0, "device_os"] = "android"
    report = validate(df)
    assert report["valid"]
    assert any("device_os" in w for w in report["warnings"])


def test_temporal_split_has_no_overlap(splits, params):
    months = {name: set(part["month"].unique()) for name, part in splits.items()}
    assert months["train"] <= set(params["split"]["train_months"])
    assert months["valid"] <= set(params["split"]["valid_months"])
    assert months["test"] <= set(params["split"]["test_months"])
    assert max(months["train"]) < min(months["valid"]) < min(months["test"])
