import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import CONFIG_PATH, MODEL_PATH, OUT_DIR
from features import FEAT_NAMES


def macro_f05(s1_ids, probs, labels, t_top, t_keep):
    df = pd.DataFrame({"s1": s1_ids, "p": probs, "y": labels})
    scores = []
    for _, g in df.groupby("s1"):
        gt = set(g.index[g["y"] == 1])
        pred = set(g.index[g["p"] >= t_keep]) if g["p"].max() >= t_top else set()
        if not gt and not pred:
            scores.append(1.0)
        elif not gt or not pred:
            scores.append(0.0)
        else:
            tp = len(gt & pred)
            prec, rec = tp / len(pred), tp / len(gt)
            scores.append((1.25 * prec * rec) / (0.25 * prec + rec) if tp else 0.0)
    return float(np.mean(scores))

if __name__ == "__main__":
    df = pd.read_parquet(OUT_DIR / "train_features.parquet")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, va_idx = next(gss.split(df, df["label"], groups=df["s1_id"]))

    X_tr, y_tr = df.iloc[tr_idx][FEAT_NAMES], df.iloc[tr_idx]["label"]
    X_va, y_va = df.iloc[va_idx][FEAT_NAMES], df.iloc[va_idx]["label"]
    s1_va = df.iloc[va_idx]["s1_id"].values

    model = lgb.LGBMClassifier(
        n_estimators=800, learning_rate=0.05, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])

    probs = model.predict_proba(X_va)[:, 1]
    best = max(
        ((macro_f05(s1_va, probs, y_va.values, tt, tk), tt, tk)
         for tt in [0.7, 0.8, 0.85, 0.9] for tk in [0.7, 0.8, 0.85, 0.9]),
        key=lambda x: x[0]
    )
    print(f"Best Val F0.5={best[0]:.4f} (t_top={best[1]}, t_keep={best[2]})")

    model.booster_.save_model(str(MODEL_PATH))
    with open(CONFIG_PATH, "wb") as f:
        pickle.dump({"feat_cols": FEAT_NAMES, "t_top": best[1], "t_keep": best[2]}, f)
    print(f"Saved model -> {MODEL_PATH}")