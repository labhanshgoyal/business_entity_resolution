import pickle

import lightgbm as lgb
import numpy as np
from common import compute_pair_features, containment, jaccard, nospaces, strip_accents
from config import CONFIG_PATH, MODEL_PATH
from preprocessing import parse_row
from train import macro_f05


def test_text_helpers():
    assert strip_accents("Café Lumière") == "Cafe Lumiere"
    assert nospaces("Café Lumière") == "CafeLumiere"
    assert jaccard("acme cloud", "acme cloud tech") == 2 / 3
    assert containment("acme cloud", "acme") == (0.5, 1.0)


def test_parse_row():
    r = parse_row("Acme Cloud Pvt Ltd", "42 MG Road Bengaluru 560001")
    assert r["legal_form"] == "pvt"
    assert "pvt" not in r["name_core"]
    assert r["postal"] == "560001"
    assert r["street_no"] == "42"
    assert r["addr_empty"] is False

    dom = parse_row("apexretail.in", "")
    assert dom["name_was_domain"] is True
    assert dom["addr_empty"] is True


def test_compute_pair_features_length():
    s1 = ("acme", "acme pvt", "42 mg road", "acm cme", "560001", "42", "AKM", False, "pvt", "India")
    c = ("acme", "acme private", "42 mg road", "acm cme", "560001", "42", "AKM", False, "private", "S2-1", False, False)
    feats = compute_pair_features(s1, c, list_size=5)
    assert len(feats) == 23
    assert feats[6] == 1  # name_exact
    assert feats[13] == 1  # postal_match
    assert feats[17] == 2  # S2 source


def test_macro_f05():
    assert macro_f05(["a", "b"], np.array([0.95, 0.10]), np.array([1, 0]), 0.9, 0.9) == 1.0
    assert macro_f05(["b"], np.array([0.95]), np.array([0]), 0.9, 0.9) == 0.0


def test_model_loads_and_predicts():
    if not MODEL_PATH.exists():
        return
    model = lgb.Booster(model_file=str(MODEL_PATH))
    with open(CONFIG_PATH, "rb") as f:
        cfg = pickle.load(f)
    x = np.zeros((1, len(cfg["feat_cols"])), dtype=np.float32)
    pred = model.predict(x)
    assert pred.shape == (1,)
    assert 0.0 <= float(pred[0]) <= 1.0
