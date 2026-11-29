"""E4: do Clairic/Clef outputs help small classical models?

Parts:
  offline   one Clairic call per bank state (3 estimates + 1 enum, action-blind)     -> cache
  analyze   train/test small models with raw / model / both feature sets            -> results/raw/e4/results.json

Targets:
  incident_soon  an SLO incident starts within the next 10 s on the real R6 run (all states)
  r6_is_best     R6's own pick is (one of) the best of the candidates (normal states)  (when to trust R6)
Evaluation: 5-fold cross-validation grouped by scenario seed (states of one scenario never sit in both train and
test), because positives are few.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import s1  # noqa: E402,F401
from s1.clairic_tasks import clairic_state  # noqa: E402
from s1.features import FEATURE_NAMES, clairic_fields, model_features, raw_features  # noqa: E402
from s1.models import Clairic  # noqa: E402
from s1.states import load_states  # noqa: E402

OUT = Path("results/raw/e4")


def part_offline(_args) -> None:
    states = load_states()
    model = Clairic()
    t0 = time.time()
    for i, s in enumerate(states):
        model.extract(clairic_state(s, None), clairic_fields())
        if i % 10 == 9:
            print(f"[{i + 1}/{len(states)}] {time.time() - t0:.0f}s rested {model.throttle.rested_s:.0f}s", flush=True)


def _dataset():
    states = load_states()
    model = Clairic(backend=_never)
    e1 = Path("results/raw/e1/offline.json")
    clef_rows = {r["sid"]: r for r in json.loads(e1.read_text())} if e1.is_file() else {}
    X = {"raw": [], "model": []}
    meta = []
    for s in states:
        r = model.cached(model.request(clairic_state(s, None), clairic_fields()))
        X["raw"].append(raw_features(s.history))
        X["model"].append(model_features(r["answers"] if r else None, clef_rows.get(s.sid)))
        meta.append({"sid": s.sid, "seed": s.seed, "kind": s.kind, "incident_soon": s.onset_within_h,
                     "r6_is_best": bool(s.scores[0] >= s.scores.max() - 1e-9), "answered": r is not None})
    X = {k: np.array(v) for k, v in X.items()}
    X["both"] = np.hstack([X["raw"], X["model"]])
    return X, meta


def _models():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    return {
        "tree_depth3": lambda: make_pipeline(SimpleImputer(strategy="median"),
                                             DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0)),
        "logistic": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                          LogisticRegression(class_weight="balanced", max_iter=2000)),
        "boosting": lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=100, class_weight="balanced",
                                                           random_state=0),
    }


def part_analyze(_args) -> None:
    from sklearn.model_selection import GroupKFold
    from sklearn.tree import export_text
    from s1.metrics import recall_at_fa, roc_auc
    X, meta = _dataset()
    out = {"n_states": len(meta), "answered": sum(m["answered"] for m in meta), "results": [], "trees": {}}
    for target, kinds in (("incident_soon", ("normal", "degraded")), ("r6_is_best", ("normal",))):
        idx = np.array([i for i, m in enumerate(meta) if m["kind"] in kinds and m["answered"]])
        y = np.array([meta[i][target] for i in idx], dtype=int)
        groups = np.array([meta[i]["seed"] for i in idx])
        for fs in ("raw", "model", "both"):
            for name, make in _models().items():
                pred = np.full(len(idx), np.nan)
                for tr, te in GroupKFold(n_splits=5).split(idx, y, groups):
                    clf = make().fit(X[fs][idx[tr]], y[tr])
                    pred[te] = clf.predict_proba(X[fs][idx[te]])[:, 1]
                out["results"].append({"target": target, "features": fs, "model": name, "n": int(len(y)),
                                       "positives": int(y.sum()), "auc": roc_auc(pred, y),
                                       "recall_at_fa10": recall_at_fa(pred, y, 0.1)})
            tree = _models()["tree_depth3"]().fit(X[fs][idx], y)
            out["trees"][f"{target}/{fs}"] = export_text(tree[-1], feature_names=FEATURE_NAMES[fs])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    for r in out["results"]:
        print(f"{r['target']:14s} {r['features']:6s} {r['model']:12s} n={r['n']} pos={r['positives']} "
              f"AUC {r['auc']:.2f} recall@10%FA {r['recall_at_fa10']:.2f}")


def _never(request):
    raise RuntimeError("cache-only")


PARTS = {"offline": part_offline, "analyze": part_analyze}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=PARTS)
    a = ap.parse_args()
    PARTS[a.part](a)
