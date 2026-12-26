import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from pipeline import GROUPS, TARGET, aligned, blend, checked, rank, stack


class PipelineTests(unittest.TestCase):
    def test_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.csv"
            pd.DataFrame({"id": [2, 1], TARGET: [.2, .7]}).to_csv(path, index=False)
            np.testing.assert_equal(aligned(path, [1, 2]), [.7, .2])
        for bad in [np.nan, 1.01, -0.3]:
            with self.assertRaises(ValueError):
                checked(np.array([bad]), 1)

    def test_blends(self):
        rng = np.random.default_rng(42)
        own = rng.random(100)
        preds = rng.random((100, 5))
        a, b, count = blend(own, preds, block=8)
        r = rank(preds)
        base = rank(own)
        target = r[:, :4].mean(axis=1)
        order = np.argsort(-abs(base - target), kind="stable")
        w = np.ones(100)
        w[order[:24]] = np.repeat([.25, .30, .35], 8)
        expected = rank(w * base + (1 - w) * target)
        np.testing.assert_allclose(a, rank(.5 * expected + .1 * r.sum(axis=1)))
        self.assertEqual(count, 100)
        np.testing.assert_allclose(b, rank(r.mean(axis=1)))
        self.assertEqual(blend(own, np.tile(own[:, None], (1, 5)), 8)[2], 0)

    def test_stack(self):
        rng = np.random.default_rng(42)
        y = np.arange(400) % 2
        train = pd.DataFrame({"id": np.arange(len(y)), TARGET: y})
        folds = np.empty_like(y)
        for k, (_, val) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(train, y)):
            folds[val] = k
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for group, names in GROUPS.items():
                folder = root / group
                folder.mkdir()
                train[["id"]].assign(fold=folds).to_csv(folder / "local_fold_registry.csv", index=False)
                for name in names:
                    np.save(folder / f"oof_{name}.npy", .3*y + .7*rng.random(len(y)))
                    np.save(folder / f"test_{name}.npy", rng.random(50))
            result = stack(train, range(50), root, root)
            checked(result, 50)
            self.assertGreater(json.loads((root / "metrics.json").read_text())["trees_fe_tabm"]["auc"], .8)

    def test_notebooks(self):
        for path in Path("notebooks").glob("*.ipynb"):
            for cell in json.loads(path.read_text(encoding="utf8"))["cells"]:
                if cell["cell_type"] == "code":
                    source = "".join(line for line in cell["source"] if not line.startswith("!"))
                    compile(source, str(path), "exec")
                    if "def encode_fold(" in source:
                        env = {"np": np, "pd": pd}
                        exec(source, env)
                        frame = pd.DataFrame({"a": [1, 1, 3], "b": [4, 4, 6]}, index=[4, 6, 9])
                        for keys in [("a",), ("a", "b")]:
                            tr, val, *_ = env["encode_fold"](frame, np.array([0, 1, 1]),
                                                             frame, frame, keys, 1.)
                            np.testing.assert_allclose(tr, [5/6, 1/3, 2/3])
                            np.testing.assert_allclose(val, [5/9, 5/9, 5/6])
