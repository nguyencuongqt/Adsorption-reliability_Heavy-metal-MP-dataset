from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adsorption_reliability.analysis import (
    ENGINEERED_FEATURE_FORMULAS,
    RAW_FEATURES,
    add_null_features,
    build_splits,
    engineer_features,
    load_config,
    load_dataset,
)


def test_dataset_identity_and_structure():
    config = load_config()
    path = ROOT / config["dataset_path"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == "f005ccf8a103eca789777c51e378bbe300f886a6fa588cbbd342b1fdd2aef885"
    df = load_dataset(config)
    assert len(df) == 1009
    assert df["aut_id"].nunique() == 23
    assert df["exp_id"].nunique() == 148
    assert df["qe"].notna().all()


def test_feature_contract():
    config = load_config()
    df = load_dataset(config)
    x = engineer_features(df)
    assert len(RAW_FEATURES) == 25
    assert len(ENGINEERED_FEATURE_FORMULAS) == 24
    assert x.shape == (1009, 49)
    augmented, null_names = add_null_features(df, config)
    x_null = engineer_features(augmented, null_names)
    assert x_null.shape == (1009, 56)


def test_split_contract():
    config = load_config()
    df = load_dataset(config)
    splits = build_splits(df, config)
    assert len(splits) == 25
    counts = pd.Series([split.regime for split in splits]).value_counts().to_dict()
    assert counts == {"random_cv": 15, "group_exp": 5, "group_aut": 5}
    for split in splits:
        assert set(split.train_index).isdisjoint(split.test_index)


def test_config_declares_all_model_parameters():
    config = json.loads((ROOT / "configs.json").read_text(encoding="utf-8"))
    assert set(config["models"]) == {
        "elastic_net",
        "lightgbm",
        "mlp_regressor",
    }

