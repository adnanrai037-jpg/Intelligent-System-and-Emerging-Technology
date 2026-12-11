"""Train and evaluate the candidate ML models for the IPMS.

Candidates (LO1 critical comparison):
  1. Rule baseline      - absolute NEWS2-style thresholds (no learning)
  2. Logistic Regression - linear, interpretable
  3. Random Forest       - bagged trees (Breiman, 2001)
  4. Hist. Gradient Boosting - boosted trees, native NaN support (Ke et al., 2017 style)
  5. Isolation Forest    - unsupervised anomaly detection (Liu et al., 2008)

Evaluation is PATIENT-WISE (no patient appears in more than one of train/val/test)
to avoid leakage between neighbouring, highly autocorrelated readings.

Run:  python -m ipms.ml.train
Outputs: models/ipms_model.joblib, models/model_card.json, docs/figures/*.png, docs/ml_results.md
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, average_precision_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..common import CLASSES, DEFAULT_THRESHOLDS, FEATURES, VITALS, featurize, rule_status
from ..simulator import STEP_MIN, simulate_dataset

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
FIGS = ROOT / "docs" / "figures"
SEED = 42
MODEL_VERSION = "1.0.0"


# --------------------------------------------------------------------------- #
def rule_predict(df: pd.DataFrame) -> np.ndarray:
    out = np.zeros(len(df), dtype=int)
    for i, row in enumerate(df[VITALS].to_dict("records")):
        out[i] = rule_status(row)[0]
    return out


def decide(proba: np.ndarray, tau_c: float, tau_w: float) -> np.ndarray:
    """Operating point: Critical if P(crit) >= tau_c, else Warning if P(warn)+P(crit) >= tau_w."""
    pred = np.zeros(len(proba), dtype=int)
    pred[proba[:, 1] + proba[:, 2] >= tau_w] = 1
    pred[proba[:, 2] >= tau_c] = 2
    return pred


def tune_thresholds(y, proba):
    """Choose tau_c / tau_w on the VALIDATION set maximising F2 (recall-weighted)."""
    def f_beta(y_true, y_pred, beta=2.0):
        tp = np.sum((y_true == 1) & (y_pred == 1)); fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        if tp == 0:
            return 0.0
        p, r = tp / (tp + fp), tp / (tp + fn)
        return (1 + beta**2) * p * r / (beta**2 * p + r)
    grid = np.linspace(0.05, 0.95, 91)
    tau_c = max(grid, key=lambda t: f_beta((y == 2).astype(int), (proba[:, 2] >= t).astype(int)))
    tau_w = max(grid, key=lambda t: f_beta((y >= 1).astype(int), ((proba[:, 1] + proba[:, 2]) >= t).astype(int)))
    return float(tau_c), float(tau_w)


def metrics(y, pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "per_class": {CLASSES[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                    "f1": float(f[i]), "support": int(s[i])} for i in range(3)},
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    }


def alert_level_eval(df: pd.DataFrame, pred: np.ndarray, cooldown_steps: int = 6) -> dict:
    """Clinically meaningful evaluation: episode-level detection and false alerts per patient-day.

    An alert fires when pred==Critical and no alert fired in the previous `cooldown_steps`
    readings of that patient (30 min), mirroring the live alert policy.
    A true critical episode = a contiguous run of label==Critical. It is 'detected' if an alert
    fires from 6 readings before its start (early warning) up to its end.
    """
    d = df[["patient_id", "step", "label"]].copy()
    d["pred"] = pred
    total_ep, detected, delays, false_alerts, patient_days = 0, 0, [], 0, 0.0
    for pid, g in d.groupby("patient_id", sort=False):
        g = g.sort_values("step")
        lab, pr = g["label"].values, g["pred"].values
        n = len(g)
        patient_days += n * STEP_MIN / 1440
        alert_idx, last = [], -10**9
        for i in range(n):
            if pr[i] == 2 and i - last > cooldown_steps:
                alert_idx.append(i); last = i
        # critical episodes
        i = 0
        ep_spans = []
        while i < n:
            if lab[i] == 2:
                j = i
                while j + 1 < n and lab[j + 1] == 2:
                    j += 1
                ep_spans.append((i, j)); i = j + 1
            else:
                i += 1
        used = set()
        for (a, b) in ep_spans:
            total_ep += 1
            hit = [k for k in alert_idx if a - 6 <= k <= b]
            if hit:
                detected += 1; used.update(hit); delays.append((hit[0] - a) * STEP_MIN)
        # false alerts: not within 6 steps before / during any critical episode (or 6 after it ends)
        for k in alert_idx:
            if k in used:
                continue
            if not any(a - 6 <= k <= b + 6 for a, b in ep_spans):
                false_alerts += 1
    return {
        "critical_episodes": total_ep,
        "episodes_detected": detected,
        "episode_sensitivity": detected / total_ep if total_ep else float("nan"),
        "median_detection_delay_min": float(np.median(delays)) if delays else float("nan"),
        "false_alerts": false_alerts,
        "false_alerts_per_patient_day": false_alerts / patient_days,
        "patient_days": patient_days,
    }


def plot_cm(cm, title, path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title, fontsize=10)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n({norm[i, j]:.1%})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    MODELS.mkdir(exist_ok=True); FIGS.mkdir(parents=True, exist_ok=True)
    print("Generating synthetic cohort ...")
    df = simulate_dataset(n_patients=260, days=2.0, seed=SEED)
    df.to_csv(ROOT / "data" / "synthetic_vitals.csv.gz", index=False)
    X_all = featurize(df)
    y_all = df["label"].values
    groups = df["patient_id"].values
    print(f"{len(df):,} readings, {df.patient_id.nunique()} patients; "
          f"class balance: {np.bincount(y_all) / len(y_all)}")

    # patient-wise split: 60 / 20 / 20
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    trval_idx, test_idx = next(gss.split(X_all, y_all, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr_rel, va_rel = next(gss2.split(X_all.iloc[trval_idx], y_all[trval_idx], groups[trval_idx]))
    tr_idx, va_idx = trval_idx[tr_rel], trval_idx[va_rel]
    Xtr, ytr = X_all.iloc[tr_idx], y_all[tr_idx]
    Xva, yva = X_all.iloc[va_idx], y_all[va_idx]
    Xte, yte = X_all.iloc[test_idx], y_all[test_idx]
    dte = df.iloc[test_idx]
    print(f"train {len(Xtr):,} | val {len(Xva):,} | test {len(Xte):,} (patient-wise split)")

    candidates = {
        "Logistic Regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                             LogisticRegression(max_iter=600, class_weight="balanced")),
        "Random Forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=5,
                                                              class_weight="balanced_subsample", n_jobs=2,
                                                              random_state=SEED)),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_depth=6,
                                                            l2_regularization=1.0, class_weight="balanced",
                                                            random_state=SEED),
    }

    results, fitted, probs_val, probs_test, timing = {}, {}, {}, {}, {}

    # Baseline 1: rules
    pred_rule = rule_predict(dte)
    results["Rule baseline (NEWS2-style)"] = {"test": metrics(yte, pred_rule),
                                              "alert": alert_level_eval(dte, pred_rule)}

    # supervised models
    for name, model in candidates.items():
        print(f"Training {name} ...")
        # 3-fold patient-grouped CV on the training portion (stability of model selection)
        cv_scores = []
        for a, b in GroupKFold(n_splits=3).split(Xtr, ytr, groups[tr_idx]):
            import sklearn.base as skb
            m = skb.clone(model).fit(Xtr.iloc[a], ytr[a])
            cv_scores.append(f1_score(ytr[b], m.predict(Xtr.iloc[b]), average="macro"))
        t1 = time.time(); model.fit(Xtr, ytr); fit_s = time.time() - t1
        pv, pt = model.predict_proba(Xva), model.predict_proba(Xte)
        tau_c, tau_w = tune_thresholds(yva, pv)
        pred = decide(pt, tau_c, tau_w)
        val_m = metrics(yva, decide(pv, tau_c, tau_w))     # used for model SELECTION (never the test set)
        t2 = time.time(); model.predict_proba(Xte.iloc[:2000]); lat_ms = (time.time() - t2) / 2000 * 1000
        size_kb = len(joblib.dumps(model)) / 1024 if hasattr(joblib, "dumps") else float("nan")
        results[name] = {"cv_macro_f1_mean": float(np.mean(cv_scores)), "cv_macro_f1_sd": float(np.std(cv_scores)),
                         "tau_c": tau_c, "tau_w": tau_w, "fit_seconds": fit_s,
                         "latency_ms_per_reading": lat_ms,
                         "val": val_m, "test": metrics(yte, pred), "alert": alert_level_eval(dte, pred)}
        fitted[name], probs_val[name], probs_test[name] = model, pv, pt

    # Unsupervised: Isolation Forest trained on NORMAL training readings only
    print("Training Isolation Forest ...")
    imp = SimpleImputer(strategy="median").fit(Xtr)
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=SEED, n_jobs=2)
    iso.fit(imp.transform(Xtr[ytr == 0]))
    sv = -iso.score_samples(imp.transform(Xva)); st = -iso.score_samples(imp.transform(Xte))
    best = (0, None)
    for tw in np.quantile(sv, np.linspace(0.70, 0.98, 29)):
        for tc in np.quantile(sv, np.linspace(0.90, 0.995, 20)):
            if tc <= tw:
                continue
            pv_ = np.where(sv >= tc, 2, np.where(sv >= tw, 1, 0))
            f = f1_score(yva, pv_, average="macro")
            if f > best[0]:
                best = (f, (tw, tc))
    tw, tc = best[1]
    pred_iso = np.where(st >= tc, 2, np.where(st >= tw, 1, 0))
    results["Isolation Forest (unsupervised)"] = {"test": metrics(yte, pred_iso),
                                                  "alert": alert_level_eval(dte, pred_iso)}

    # ---- model selection: highest Critical recall subject to macro-F1, ties -> macro-F1 -------------
    supervised = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
    # selection uses VALIDATION metrics only, so the test set stays an unbiased final estimate
    chosen = max(supervised, key=lambda n: (results[n]["val"]["macro_f1"] * 0.5 +
                                            results[n]["val"]["per_class"]["Critical"]["recall"] * 0.5))
    print("Chosen model:", chosen)

    # ---- robustness: sensor dropout stress test on the chosen model --------------------------
    rng = np.random.default_rng(SEED)
    robust = {}
    for frac in (0.0, 0.1, 0.2, 0.3, 0.5):
        Xs = Xte.copy()
        for v in ("hr", "spo2", "sbp", "dbp", "temp"):
            mask = rng.random(len(Xs)) < frac
            Xs.loc[mask, v] = np.nan
            for extra in (f"{v}_dev", f"{v}_roll3"):
                if extra in Xs.columns:
                    Xs.loc[mask, extra] = np.nan
        pt = fitted[chosen].predict_proba(Xs)
        pr = decide(pt, results[chosen]["tau_c"], results[chosen]["tau_w"])
        robust[str(frac)] = {"macro_f1": float(f1_score(yte, pr, average="macro")),
                             "critical_recall": float(precision_recall_fscore_support(yte, pr, labels=[2], zero_division=0)[1][0])}
    results[chosen]["dropout_robustness"] = robust

    # ---- permutation importance (global explainability) ---------------------------------------
    sub = np.random.default_rng(SEED).choice(len(Xte), size=min(6000, len(Xte)), replace=False)
    pi = permutation_importance(fitted[chosen], Xte.iloc[sub], yte[sub], n_repeats=4, random_state=SEED,
                                scoring="f1_macro", n_jobs=1)
    imp_series = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)

    # ---- figures ----------------------------------------------------------------------------
    for name, r in results.items():
        slug = name.split(" (")[0].lower().replace(" ", "_")
        plot_cm(r["test"]["confusion_matrix"], name, FIGS / f"cm_{slug}.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(results)
    x = np.arange(len(names)); w = 0.27
    ax.bar(x - w, [results[n]["test"]["macro_f1"] for n in names], w, label="Macro F1", color="#3b6ea5")
    ax.bar(x, [results[n]["test"]["per_class"]["Critical"]["recall"] for n in names], w,
           label="Critical recall", color="#c0392b")
    ax.bar(x + w, [results[n]["test"]["per_class"]["Critical"]["precision"] for n in names], w,
           label="Critical precision", color="#7f8c8d")
    ax.set_xticks(x, [n.replace(" (", "\n(") for n in names], fontsize=7); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8); ax.set_title("Model comparison on held-out patients")
    fig.tight_layout(); fig.savefig(FIGS / "model_comparison.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    imp_series.head(12)[::-1].plot.barh(ax=ax, color="#3b6ea5")
    ax.set_xlabel("Drop in macro-F1 when feature is shuffled"); ax.set_title(f"Permutation importance - {chosen}")
    fig.tight_layout(); fig.savefig(FIGS / "feature_importance.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for name in supervised:
        pr_, rc_, _ = precision_recall_curve((yte == 2).astype(int), probs_test[name][:, 2])
        ax.plot(rc_, pr_, label=f"{name} (AP={average_precision_score((yte == 2).astype(int), probs_test[name][:, 2]):.2f})")
    ax.set_xlabel("Recall (Critical)"); ax.set_ylabel("Precision"); ax.legend(fontsize=8)
    ax.set_title("Precision-recall: Critical class"); fig.tight_layout()
    fig.savefig(FIGS / "pr_curves.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.bar(["Normal", "Warning", "Critical"], np.bincount(y_all) / len(y_all), color=["#4c956c", "#e0a458", "#c0392b"])
    ax.set_ylabel("Share of readings"); ax.set_title("Class balance (synthetic cohort)")
    fig.tight_layout(); fig.savefig(FIGS / "class_balance.png", dpi=160); plt.close(fig)

    # example timeline: test patient with a critical episode
    dd = dte.copy(); dd["pred"] = decide(probs_test[chosen], results[chosen]["tau_c"], results[chosen]["tau_w"])
    pid = dd[dd.label == 2].patient_id.value_counts().index[0]
    g = dd[dd.patient_id == pid].reset_index(drop=True)
    fig, axs = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    axs[0].plot(g["hr"], color="#c0392b"); axs[0].set_ylabel("HR")
    axs[1].plot(g["spo2"], color="#3b6ea5"); axs[1].set_ylabel("SpO2")
    axs[2].step(g.index, g["label"], where="post", label="True state", color="black")
    axs[2].step(g.index, g["pred"] + 0.04, where="post", label="Model", color="#e67e22")
    axs[2].set_yticks([0, 1, 2], CLASSES); axs[2].legend(fontsize=8); axs[2].set_xlabel("Reading index (5-min)")
    fig.suptitle(f"Example held-out patient {pid}"); fig.tight_layout()
    fig.savefig(FIGS / "example_patient.png", dpi=160); plt.close(fig)

    # ---- persist chosen model ------------------------------------------------------------------
    bundle = {"model": fitted[chosen], "name": chosen, "features": FEATURES, "classes": CLASSES,
              "tau_c": results[chosen]["tau_c"], "tau_w": results[chosen]["tau_w"],
              "version": MODEL_VERSION, "trained_at": datetime.now(timezone.utc).isoformat(),
              "train_rows": int(len(Xtr)), "synthetic_only": True}
    joblib.dump(bundle, MODELS / "ipms_model.joblib", compress=3)
    size_kb = (MODELS / "ipms_model.joblib").stat().st_size / 1024
    card = {"version": MODEL_VERSION, "chosen": chosen, "model_size_kb": round(size_kb, 1),
            "tau_c": bundle["tau_c"], "tau_w": bundle["tau_w"], "trained_at": bundle["trained_at"],
            "data": {"patients": int(df.patient_id.nunique()), "readings": int(len(df)),
                     "train": int(len(Xtr)), "val": int(len(Xva)), "test": int(len(Xte)),
                     "class_balance": (np.bincount(y_all) / len(y_all)).round(4).tolist(), "synthetic": True},
            "results": results, "permutation_importance": imp_series.round(5).to_dict(),
            "intended_use": "Educational prototype. Decision SUPPORT only; not a medical device. "
                            "Trained on synthetic data - performance on real patients is unknown.",
            "limitations": ["Synthetic labels derived from simulated episode state",
                            "Not validated on real populations; may under-perform for under-represented groups",
                            "Five-reading trend window; cannot see slower deterioration"]}
    (MODELS / "model_card.json").write_text(json.dumps(card, indent=2))

    # ---- markdown summary for the report ---------------------------------------------------------
    lines = ["# ML results (held-out patients)\n", f"Chosen model: **{chosen}**\n",
             "| Model | Accuracy | Macro-F1 | Crit. precision | Crit. recall | Crit. F1 | Episode sens. | False alerts / patient-day |",
             "|---|---|---|---|---|---|---|---|"]
    for n, r in results.items():
        c = r["test"]["per_class"]["Critical"]
        lines.append(f"| {n} | {r['test']['accuracy']:.3f} | {r['test']['macro_f1']:.3f} | {c['precision']:.3f} | "
                     f"{c['recall']:.3f} | {c['f1']:.3f} | {r['alert']['episode_sensitivity']:.3f} | "
                     f"{r['alert']['false_alerts_per_patient_day']:.2f} |")
    (ROOT / "docs" / "ml_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nDone in {time.time() - t0:.0f}s. Model size {size_kb:.0f} KB")


if __name__ == "__main__":
    main()
