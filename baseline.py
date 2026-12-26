"""CPU benchmark using competition CSVs or deterministic synthetic data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def features(df):
    x = df.drop(columns=["id", "addicted_label"], errors="ignore").copy()
    total = x.social_media_hours + x.gaming_hours + x.work_study_hours
    x["missing"] = x.isna().sum(axis=1)
    x["residual"] = x.daily_screen_time_hours - total
    x["weekend_delta"] = x.weekend_screen_time - x.daily_screen_time_hours
    for c in x.select_dtypes(exclude="number"):
        x[c] = x[c].astype("category")
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.demo:
        rng = np.random.default_rng(42)
        cols = ["daily_screen_time_hours", "social_media_hours", "gaming_hours",
                "work_study_hours", "weekend_screen_time"]
        df = pd.DataFrame(rng.uniform(0, 5, (3000, 5)), columns=cols)
        df["id"] = np.arange(len(df))
        df["gender"] = rng.choice(["A", "B"], len(df))
        df["addicted_label"] = (df[cols[0]] + rng.normal(size=len(df)) > 2.5).astype(int)
        df.loc[::7, cols[0]] = np.nan
        train, test = df.iloc[:2400], df.iloc[2400:].drop(columns="addicted_label")
    else:
        train, test = [pd.read_csv(args.data / name) for name in ("train.csv", "test.csv")]
    x, z = features(train), features(test)
    y = train.addicted_label.to_numpy()
    oof = np.zeros(len(x))
    pred = np.zeros(len(z))
    for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y)):
        clf = HistGradientBoostingClassifier(max_iter=12 if args.demo else 300,
                                            categorical_features="from_dtype", random_state=42+k)
        clf.fit(x.iloc[tr], y[tr])
        oof[va] = clf.predict_proba(x.iloc[va])[:, 1]
        pred += clf.predict_proba(z)[:, 1] / 5
    out = Path("outputs") / ("demo" if args.demo else "baseline")
    out.mkdir(parents=True, exist_ok=True)
    train[["id", "addicted_label"]].assign(oof=oof).to_csv(out / "oof.csv", index=False)
    test[["id"]].assign(addicted_label=pred).to_csv(out / "submission.csv", index=False)
    print(out, "OOF ROC-AUC", roc_auc_score(y, oof))


if __name__ == "__main__":
    main()
