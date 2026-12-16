import copy

from champion import differences

PARAMS = {
    "training": {"head": "cnn"},
    "feature_extraction": {"type": "logmel", "features_dir": "a", "n_mels": 40},
    "model": {"cnn": {"dropout": 0.3}, "xgboost": {"max_depth": 6}},
}


def test_ignores_cache_dir_and_other_head():
    current = copy.deepcopy(PARAMS)
    current["feature_extraction"]["features_dir"] = "b"
    current["model"]["xgboost"]["max_depth"] = 3
    assert differences(PARAMS, current) == []


def test_reports_changed_and_added_settings():
    current = copy.deepcopy(PARAMS)
    current["feature_extraction"]["n_mels"] = 13
    current["model"]["cnn"]["precision"] = "mixed_bfloat16"
    assert [d.split(":")[0] for d in differences(PARAMS, current)] == [
        "feature_extraction.n_mels",
        "model.cnn.precision",
    ]
