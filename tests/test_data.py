import io

import numpy as np
import pandas as pd
import pytest

from fraudguard.data import KAGGLE_COLUMNS, DatasetError, load_table, make_synthetic_transactions, validate_dataset


def test_synthetic_matches_kaggle_schema_and_is_imbalanced():
    df = make_synthetic_transactions(n_rows=5000, fraud_rate=0.01, seed=1)
    assert list(df.columns) == KAGGLE_COLUMNS
    assert len(df) == 5000
    assert 0.005 < df["Class"].mean() < 0.02
    assert (df["Amount"] > 0).all()


def test_synthetic_is_reproducible():
    pd.testing.assert_frame_equal(make_synthetic_transactions(500, seed=3), make_synthetic_transactions(500, seed=3))


def test_load_csv_and_reject_other_types():
    buf = io.BytesIO(b"a,b,Class\n1,2,0\n")
    assert load_table(buf, "x.csv").shape == (1, 3)
    with pytest.raises(DatasetError):
        load_table(io.BytesIO(b"{}"), "x.json")


def test_validate_drops_bad_rows_and_text_columns():
    df = make_synthetic_transactions(1000, fraud_rate=0.05, seed=2)
    df["merchant"] = "shop"
    df.loc[0, "V1"] = np.nan
    df = pd.concat([df, df.iloc[[5]]])
    clean, summary = validate_dataset(df, "Class")
    assert "merchant" not in clean.columns
    assert summary.dropped_columns == ["merchant"]
    assert summary.dropped_rows == 2
    assert summary.rows == len(clean) == 999


@pytest.mark.parametrize(
    "frame,target,msg",
    [
        (pd.DataFrame({"a": [1, 2], "Class": [0, 1]}), "Missing", "not found"),
        (pd.DataFrame({"a": range(30), "Class": [0, 1, 2] * 10}), "Class", "only 0"),
        (pd.DataFrame({"a": range(30), "Class": [0] * 28 + [1] * 2}), "Class", "at least"),
        (pd.DataFrame({"a": ["x"] * 30, "Class": [0, 1] * 15}), "Class", "No numeric"),
    ],
)
def test_validate_errors(frame, target, msg):
    with pytest.raises(DatasetError, match=msg):
        validate_dataset(frame, target)
