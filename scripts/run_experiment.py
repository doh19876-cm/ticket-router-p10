"""Reproduces every number and figure in the final report (Project 10).

Usage (from the code/ folder):  python scripts/run_experiment.py --seed 42
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from starter import student_core as sc  # noqa: E402

LABELS = list(sc.LABELS)
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True, parents=True)


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0, labels=LABELS)
    return dict(acc=accuracy_score(y_true, y_pred), p=p, r=r, f1=f)


def build_models(texts, labels):
    models = {}
    t0 = time.perf_counter()
    models["BoW + NB"] = sc.train_model(texts, labels, "bow_nb")
    t_nb = time.perf_counter() - t0
    t0 = time.perf_counter()
    models["Hybrid TF-IDF + SVM"] = sc.train_model(texts, labels, "tfidf_svm")
    t_svm = time.perf_counter() - t0
    # ablations
    ab1 = Pipeline([("v", TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                          sublinear_tf=True)),
                    ("c", LinearSVC(C=1.0, class_weight="balanced", random_state=42))])
    ab1.fit(texts, labels)
    models["Word TF-IDF + LinearSVC (no cleaning, no char n-grams)"] = ab1
    # same as final but without boilerplate/clause preprocessing
    from sklearn.pipeline import FeatureUnion
    from sklearn.calibration import CalibratedClassifierCV
    feats = FeatureUnion([
        ("w", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)),
        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
    ])
    ab2 = Pipeline([("f", feats),
                    ("c", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced",
                                                           random_state=42), cv=3))])
    ab2.fit(texts, labels)
    models["Hybrid TF-IDF + SVM without preprocessor"] = ab2
    return models, {"BoW + NB": t_nb, "Hybrid TF-IDF + SVM": t_svm}


def pred(model, texts):
    """Same decision rule as the app (degenerate-input guard + model)."""
    return sc.predict(model, list(texts))


def pred_raw(model, texts):
    return [str(x) for x in model.predict(list(texts))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    D = ROOT / "data"
    tr = pd.read_csv(D / "train.csv")
    va = pd.read_csv(D / "validation.csv")
    te = pd.read_csv(D / "test.csv")
    hc = pd.read_csv(D / "hard_cases.csv")
    ex = pd.read_csv(D / "extra_test_heldout.csv")

    models, train_time = build_models(list(tr.text), list(tr.label))
    res = {}
    main_names = ["BoW + NB", "Hybrid TF-IDF + SVM"]

    for name, m in models.items():
        res[name] = {}
        for sname, df in [("validation", va), ("test", te), ("hard", hc), ("extra", ex)]:
            res[name][sname] = metrics(list(df.label), pred(m, df.text))
        # inference latency per ticket (ms)
        t0 = time.perf_counter()
        for t in te.text[:200]:
            m.predict([t])
        res[name]["latency_ms"] = (time.perf_counter() - t0) / 200 * 1000
    res["train_time_s"] = train_time

    # hard-case breakdown
    kinds = (["typo", "paraphrase", "irrelevant"] * 6) + ["ambiguous"] * 6
    hc["kind"] = kinds
    hb = {}
    for name in main_names:
        p = np.array(pred(models[name], hc.text))
        hc[f"pred_{name}"] = p
        hb[name] = {k: float((p[hc.kind == k] == hc.label[hc.kind == k]).mean())
                    for k in ["typo", "paraphrase", "irrelevant", "ambiguous"]}
    res["hard_breakdown"] = hb
    hc.to_csv(OUT / "hard_predictions.csv", index=False)

    # confusion matrices (test + extra)
    cms = {}
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for i, sname in enumerate(["test", "extra"]):
        df = te if sname == "test" else ex
        for j, name in enumerate(main_names):
            p = pred(models[name], df.text)
            cm = confusion_matrix(df.label, p, labels=LABELS)
            cms[f"{sname}|{name}"] = cm.tolist()
            ax = axes[i][j]
            ax.imshow(cm, cmap="Greys")
            ax.set_xticks(range(6)); ax.set_yticks(range(6))
            ax.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(LABELS, fontsize=8)
            for a in range(6):
                for b in range(6):
                    ax.text(b, a, cm[a, b], ha="center", va="center", fontsize=8,
                            color="white" if cm[a, b] > cm.max() / 2 else "black")
            ax.set_title(f"{name} on {sname}", fontsize=9)
            ax.set_xlabel("Predicted", fontsize=8); ax.set_ylabel("Actual", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "confusion.png", dpi=200)
    plt.close()
    res["confusion"] = cms

    # error analysis (misclassified examples on test + extra, both models)
    errs = []
    for sname, df in [("test", te), ("extra", ex), ("validation", va)]:
        for name in main_names:
            p = pred(models[name], df.text)
            probs = models[name].predict_proba(list(df.text))
            cls = list(models[name].classes_)
            for i, (t, y, yh) in enumerate(zip(df.text, df.label, p)):
                if y != yh:
                    errs.append(dict(split=sname, model=name, id=df.ticket_id[i], text=t,
                                     true=y, pred=yh,
                                     conf=float(probs[i].max())))
    pd.DataFrame(errs).to_csv(OUT / "errors.csv", index=False)

    # degenerate / scenario tests with final model
    scen = ["", " ", "a", "?", "   ?  ", "12", "ok"]
    res["degenerate"] = {repr(s): sc.predict_proba_single(models["Hybrid TF-IDF + SVM"], s)[:2]
                         for s in scen}

    # margin (ambiguity alert) statistics on hard ambiguous cases
    m = models["Hybrid TF-IDF + SVM"]
    amb = hc[hc.kind == "ambiguous"]
    marg = []
    for t in amb.text:
        _, _, pd_ = sc.predict_proba_single(m, t)
        s = sorted(pd_.values(), reverse=True)
        marg.append(s[0] - s[1])
    res["ambiguous_margins"] = marg
    # alert rate at 0.20 on test
    ms = []
    for t in te.text:
        _, _, pd_ = sc.predict_proba_single(m, t)
        s = sorted(pd_.values(), reverse=True)
        ms.append(s[0] - s[1])
    res["test_alert_rate_0.20"] = float(np.mean(np.array(ms) <= 0.20))
    ms = []
    for t in ex.text:
        _, _, pd_ = sc.predict_proba_single(m, t)
        s = sorted(pd_.values(), reverse=True)
        ms.append(s[0] - s[1])
    res["extra_alert_rate_0.20"] = float(np.mean(np.array(ms) <= 0.20))

    # multi-seed robustness: regenerate corpus with other seeds, train, test
    seeds = [42, 7, 123, 2026, 31415]
    ms_res = {n: [] for n in main_names}
    for s in seeds:
        with tempfile.TemporaryDirectory() as td:
            subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_tickets.py"),
                            "--seed", str(s), "--out-dir", td], check=True,
                           stdout=subprocess.DEVNULL)
            a = pd.read_csv(Path(td) / "train.csv")
            b = pd.read_csv(Path(td) / "test.csv")
            mm, _ = build_models(list(a.text), list(a.label))
            for n in main_names:
                ms_res[n].append(metrics(list(b.label), pred(mm[n], b.text)))
    res["multiseed"] = {n: {k: [r[k] for r in v] for k in ["acc", "p", "r", "f1"]}
                        for n, v in ms_res.items()}
    res["seeds"] = seeds

    # exact duplicates between train and test (leak check)
    res["dup_train_test"] = int(te.text.isin(set(tr.text)).sum())
    res["dup_train_extra"] = int(ex.text.isin(set(tr.text)).sum())
    res["n"] = dict(train=len(tr), val=len(va), test=len(te), hard=len(hc), extra=len(ex))


    # ---- extra analyses on the held-out set -------------------------------
    import math
    from scipy.stats import binomtest
    def wilson(k, n, z=1.96):
        ph = k / n; d = 1 + z * z / n; c = ph + z * z / (2 * n)
        a = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
        return (c - a) / d, (c + a) / d
    y = ex.label.values
    ok = {n: np.array(pred(models[n], ex.text)) == y for n in main_names}
    multi = ex.text.str.contains(
        r"Also,|Not sure if related|On top of that|By the way, (?:i|the|there)", regex=True).values
    res["extra_multi"] = {n: dict(multi_n=int(multi.sum()), multi_acc=float(ok[n][multi].mean()),
                                  single_n=int((~multi).sum()), single_acc=float(ok[n][~multi].mean()))
                          for n in main_names}
    b01 = int(((~ok[main_names[0]]) & ok[main_names[1]]).sum())
    b10 = int((ok[main_names[0]] & ~ok[main_names[1]]).sum())
    res["mcnemar_extra"] = dict(svm_only=b01, nb_only=b10,
                                p=float(binomtest(b01, b01 + b10, 0.5).pvalue))
    res["wilson_extra"] = {n: wilson(int(ok[n].sum()), len(ex)) for n in main_names}
    res["wilson_hard"] = {n: wilson(int(round(res[n]["hard"]["acc"] * 24)), 24) for n in main_names}
    per_class = {}
    for n in main_names:
        pr, rc, f1, sup = precision_recall_fscore_support(y, pred(models[n], ex.text),
                                                          labels=LABELS, zero_division=0)
        per_class[n] = {l: dict(p=float(a), r=float(b), f1=float(c))
                        for l, a, b, c in zip(LABELS, pr, rc, f1)}
    res["extra_per_class"] = per_class
    pr_ = m.predict_proba(list(ex.text)); conf = pr_.max(1)
    srt = np.sort(pr_, 1); mar = srt[:, -1] - srt[:, -2]
    okm = ok["Hybrid TF-IDF + SVM"]
    res["conf_correct_vs_wrong"] = dict(correct=float(conf[okm].mean()), wrong=float(conf[~okm].mean()),
                                        wrong_conf_ge_0_8=int(((conf >= .8) & ~okm).sum()))
    res["margin_sweep"] = [dict(tau=t, alert_rate=float((mar <= t).mean()),
                                alerts=int((mar <= t).sum()),
                                errors_caught=int(((mar <= t) & ~okm).sum()),
                                false_alarms=int(((mar <= t) & okm).sum()),
                                n_errors=int((~okm).sum()))
                           for t in [0.1, 0.2, 0.3, 0.4]]
    dup = te.text.isin(set(tr.text)).values
    p_te = np.array(pred(m, te.text))
    res["test_nondup_acc"] = float((p_te[~dup] == te.label.values[~dup]).mean())
    res["test_dup_n"] = int(dup.sum())
    res["train_unique_texts"] = int(tr.text.nunique())
    for t in ["12", "ok", "hello", "asdfgh", "Wifi down", "I need help", "The"]:
        res["degenerate"][repr(t)] = sc.predict_proba_single(m, t)[:2]

    with open(OUT / "results.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps({k: res[k] for k in res if k not in ("confusion",)}, indent=1, default=float))


if __name__ == "__main__":
    main()
