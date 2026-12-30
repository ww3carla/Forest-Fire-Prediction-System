"""Evaluates models/fire_model.pkl without retraining or overwriting it.

Rebuilds the exact train/test split used by train_master_model.py, then checks
class balance, held-out metrics, leakage, generalisation to new locations and
the effect of the values the frontend sends.

Run from any folder:  python scripts/evaluate_model.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    classification_report, confusion_matrix, f1_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FEATURES = ["temp", "wind", "humidity", "vegetation", "soil_moisture"]
SEED = 42


def load_training_rows():
    """Same rows, in the same order, as master_fire_data.csv after dropna().

    The Morocco rows have no humidity, so dropna() removes every one of them.
    What is left is Portugal + global, with constant vegetation/soil_moisture.
    """
    pt = pd.read_csv(DATA / "forest_fire_area_dataset" / "forestfires.csv")
    glob = pd.read_csv(DATA / "global_fireforest" / "final_dataset.csv")
    df = pd.concat([
        pd.DataFrame({"temp": pt["temp"], "wind": pt["wind"], "humidity": pt["RH"],
                      "occured": (pt["area"] > 0).astype(int)}),
        pd.DataFrame({"temp": glob["temp_mean"], "wind": glob["wind_speed_max"],
                      "humidity": glob["humidity_min"], "occured": glob["occured"]}),
    ], ignore_index=True)
    df["vegetation"], df["soil_moisture"] = 0.5, 0.3
    return df, glob


def summary(name, y, p):
    pred = (p > 0.5).astype(int)
    print(f"{name:<34} n={len(y):>6}  acc={np.mean(pred == y):.3f}  "
          f"bal_acc={balanced_accuracy_score(y, pred):.3f}  "
          f"prec={precision_score(y, pred, zero_division=0):.3f}  "
          f"rec={recall_score(y, pred):.3f}  f1={f1_score(y, pred):.3f}  "
          f"mcc={matthews_corrcoef(y, pred):.3f}  roc_auc={roc_auc_score(y, p):.3f}  "
          f"pr_auc={average_precision_score(y, p):.3f}  brier={brier_score_loss(y, p):.3f}")


def main():
    model = joblib.load(ROOT / "models" / "fire_model.pkl")
    df, glob = load_training_rows()
    X, y = df[FEATURES], df["occured"].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    trained_on = int(model.estimators_[0].tree_.weighted_n_node_samples[0])
    assert trained_on == len(X_tr), f"model saw {trained_on} rows, split has {len(X_tr)}"

    print("== 1. Data and class balance")
    print(f"rows={len(df)}  train={len(X_tr)}  test={len(X_te)}")
    print(f"fire share: train={y_tr.mean():.3f}  test={y_te.mean():.3f}")
    neg = glob[glob["occured"] == 0]
    print(f"global rows labelled 0 that still have fire radiative power > 0: "
          f"{(neg['frp'] > 0).sum()} of {len(neg)}")

    print("\n== 2. Held-out test set (rows the model never saw)")
    p = model.predict_proba(X_te)[:, 1]
    pred = (p > 0.5).astype(int)
    summary("Random Forest, train rows", y_tr, model.predict_proba(X_tr)[:, 1])
    summary("Random Forest, test rows", y_te, p)
    summary("Always predict fire", y_te, np.ones(len(y_te)))
    logreg = make_pipeline(StandardScaler(), LogisticRegression())
    logreg.fit(X_tr.iloc[:, :3], y_tr)
    summary("Logistic Regression, test rows", y_te, logreg.predict_proba(X_te.iloc[:, :3])[:, 1])
    rng = np.random.default_rng(SEED)
    y_arr = y_te.to_numpy()
    boot = [roc_auc_score(y_arr[i], p[i])
            for i in (rng.integers(0, len(p), len(p)) for _ in range(300))]
    print("Random Forest ROC-AUC 95% bootstrap interval:", np.percentile(boot, [2.5, 97.5]).round(3))
    print("confusion matrix [[TN FP] [FN TP]]:", confusion_matrix(y_te, pred).tolist())
    print(classification_report(y_te, pred, digits=3))

    is_portugal = X_te.index < 517
    summary("  test rows from Portugal", y_te[is_portugal], p[is_portugal])
    summary("  test rows from global set", y_te[~is_portugal], p[~is_portugal])

    seen = pd.MultiIndex.from_frame(X_te[FEATURES[:3]]).isin(
        pd.MultiIndex.from_frame(X_tr[FEATURES[:3]]))
    print(f"test rows whose exact features also occur in train: {seen.mean():.1%}")
    summary("  test rows without those twins", y_te[~seen], p[~seen])

    print("\n== 3. New locations: 5-fold CV grouped by 5-degree map cells (retrained copies)")
    Xg = df.iloc[517:][FEATURES].reset_index(drop=True)
    yg = df.iloc[517:]["occured"].astype(int).reset_index(drop=True)
    cells = (np.floor(glob["lat"] / 5).astype(int).astype(str) + "_"
             + np.floor(glob["lon"] / 5).astype(int).astype(str))
    oof = np.zeros(len(Xg))
    for tr, te in GroupKFold(5).split(Xg, yg, cells):
        fold = clone(model).fit(Xg.iloc[tr], yg.iloc[tr])
        oof[te] = fold.predict_proba(Xg.iloc[te])[:, 1]
    summary("Random Forest, unseen cells", yg, oof)

    print("\n== 4. What precision becomes when fires are rare")
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    tpr, fpr = tp / (tp + fn), fp / (fp + tn)
    for prev in (0.5, 0.1, 0.01, 0.001):
        prec = tpr * prev / (tpr * prev + fpr * (1 - prev))
        print(f"fire share {prev:>6.1%}: precision={prec:.3f}  (recall stays {tpr:.3f})")

    print("\n== 5. Observed fire rate per API status band")
    band = pd.cut(p * 100, [-1, 30, 70, 101], right=False, labels=["Low", "Moderate", "High"])
    print(pd.DataFrame({"y": y_arr, "band": band}).groupby("band", observed=False)["y"]
          .agg(rows="size", fire_rate="mean").round(3))

    print("\n== 6. Effect of the values sent by the frontend")
    print("feature importances:", dict(zip(FEATURES, model.feature_importances_.round(3).tolist())))
    print("splits per feature:", dict(zip(FEATURES, sum(
        np.bincount(t.tree_.feature[t.tree_.feature >= 0], minlength=5)
        for t in model.estimators_).tolist())))
    changed = X_te.copy()
    changed["vegetation"] = rng.uniform(-1, 1, len(changed))
    changed["soil_moisture"] = rng.uniform(0, 1, len(changed))
    print("largest change when vegetation/soil_moisture are random:",
          np.abs(model.predict_proba(changed)[:, 1] - p).max())
    # Training wind looks like km/h; OpenWeather returns m/s unless told otherwise.
    ms = X_te.copy()
    ms["wind"] = (ms["wind"] / 3.6).round(1)
    p_ms = model.predict_proba(ms)[:, 1]
    band_ms = pd.cut(p_ms * 100, [-1, 30, 70, 101], right=False, labels=["Low", "Moderate", "High"])
    summary("test rows with wind sent in m/s", y_te, p_ms)
    print(f"mean change in risk: {np.abs(p_ms - p).mean() * 100:.1f} points; "
          f"status changes for {(np.asarray(band_ms) != np.asarray(band)).mean():.1%} of rows")


if __name__ == "__main__":
    main()
