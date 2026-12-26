"""Rebuild OOF scores, the rank stack and optional conditional submissions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

TARGET = "addicted_label"
GROUPS = {
    "trees": ["xgb_raw", "lgb_raw", "cat_raw"],
    "features": ["exact_lookup_lgb", "exact_fe_cat"],
    "neural": ["tabm"],
}


def rank(x):
    return (rankdata(x, axis=0) - 0.5) / len(x)


def checked(x, size):
    # Fold averaging in float32 can overshoot 1 by a few ULPs.
    if x.shape != (size,) or not np.isfinite(x).all() or x.min() < -1e-7 or x.max() > 1+1e-7:
        raise ValueError("Invalid prediction shape, range or missing values")
    return x.clip(0, 1)


def aligned(path, ids):
    df = pd.read_csv(path, index_col="id")
    if not df.index.is_unique or len(df) != len(ids):
        raise ValueError(f"Invalid IDs in {path}")
    return checked(df.loc[ids, TARGET].to_numpy(float), len(ids))


def stack(train, test, root, out):
    y = train[TARGET].to_numpy()
    fold = np.full(len(y), -1)
    for k, (_, val) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(train, y)):
        fold[val] = k
    scores = {}

    def record(name, pred):
        scores[name] = dict(auc=roc_auc_score(y, pred), folds=[
            roc_auc_score(y[fold == k], pred[fold == k]) for k in range(5)])
        print(name, round(scores[name]["auc"], 8))

    columns = []
    for group, names in GROUPS.items():
        folder = root / group
        if group != "features":
            registry = pd.read_csv(folder / "local_fold_registry.csv")
            np.testing.assert_array_equal(registry.id, train.id)
            np.testing.assert_array_equal(registry.fold, fold)
        for name in names:
            pair = [checked(np.load(folder / f"{part}_{name}.npy"), n)
                    for part, n in (("oof", len(train)), ("test", len(test)))]
            record(name, pair[0])
            columns.append(pair)
    x, z = [ndtri(rank(np.column_stack(values))) for values in zip(*columns)]
    audit = train[["id", TARGET]].assign(fold=fold)
    for width, label in [(5, "trees_fe"), (6, "trees_fe_tabm")]:
        pred = np.zeros(len(y))
        model = LogisticRegression(C=0.1, max_iter=500, tol=1e-7)
        for k in range(5):
            val = fold == k
            model.fit(x[~val, :width], y[~val])
            pred[val] = model.predict_proba(x[val, :width])[:, 1]
        audit[label] = pred
        record(label, pred)
    model.fit(x, y)
    audit.to_csv(out / "oof.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(scores, indent=2), encoding="utf8")
    return model.predict_proba(z)[:, 1]


def blend(own, sources, block=25000):
    """First four columns define disagreement. All five enter the final mean."""
    if sources.shape != (len(own), 5) or len(own) < 3 * block:
        raise ValueError("Expected five sources and at least three blocks")
    a, r = rank(own), rank(sources)
    strong = r[:, :4].mean(axis=1)
    order = np.argsort(-np.abs(a - strong), kind="stable")
    corrected = a.copy()
    for i, weight in enumerate((0.25, 0.30, 0.35)):
        idx = order[i * block:(i + 1) * block]
        corrected[idx] = weight * a[idx] + (1 - weight) * strong[idx]
    tiered = rank(0.5 * rank(corrected) + 0.1 * r.sum(axis=1))
    disputed = np.ptp(r, axis=1) >= 0.10
    consensus = rank(np.where(disputed, r.mean(axis=1), r[:, 0]))
    return tiered, consensus, disputed.sum()


def main():
    parser = argparse.ArgumentParser()
    for name in ("data", "artifacts", "outputs"):
        parser.add_argument("--" + name, type=Path, default=Path(name))
    parser.add_argument("--external", type=Path)
    parser.add_argument("--own", type=Path, help="Precomputed test NPY in original order")
    args = parser.parse_args()
    out = args.outputs
    out.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(args.data / "test.csv", usecols=["id"])
    if not test.id.is_unique:
        raise ValueError("Duplicate test IDs")

    def save(name, pred):
        test.assign(**{TARGET: checked(pred, len(test))}).to_csv(out / name, index=False)

    if args.own:
        own = np.load(args.own)
    else:
        train = pd.read_csv(args.data / "train.csv", usecols=["id", TARGET])
        if not train.id.is_unique or train.id.isin(test.id).any():
            raise ValueError("Invalid train IDs")
        with threadpool_limits(limits=2):
            own = stack(train, test, args.artifacts, out)
    save("own.csv", own)
    if args.external:
        sources = np.column_stack([aligned(args.external / f"p{i}.csv", test.id)
                                   for i in range(1, 6)])
        tiered, consensus, count = blend(own, sources)
        save("top75k.csv", tiered)
        save("consensus.csv", consensus)
        print("Consensus replacements", count)


if __name__ == "__main__":
    main()
