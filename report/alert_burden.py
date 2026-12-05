"""Frozen alert threshold and alert burden across three independent cohorts (reviewer request).

Usage (from the repo root):  python report/alert_burden.py     (about 5 minutes on a laptop CPU)

The alert threshold is set once, on the development cohort (seed 2026), as the score that gives
10 alerts per 100 patient-weeks. It is then applied UNCHANGED to cohorts generated with seeds 11
and 37. Each cohort is scored with its own patient-grouped out-of-fold predictions. The script
reports, per cohort: realised alert rate, window-level and event-level sensitivity, PPV,
calibration-in-the-large and patient-level alert burden. Writes model/alert_burden.json.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hridaytwin import config                                         # noqa: E402
from hridaytwin.model import (build_dataset, feature_sets,            # noqa: E402
                              oof_scores, operating_point)
from hridaytwin.synth import simulate                                 # noqa: E402

DEV_SEED, CONFIRM_SEEDS, BUDGET = 2026, (11, 37), 0.10
frozen_threshold = None
results = {}

for seed in (DEV_SEED, *CONFIRM_SEEDS):
    ehr, daily, events, latent, truth, cal = simulate(seed=seed)
    df, _ = build_dataset(ehr, daily, events, cal)
    cols = [c for c in df.columns if not c.startswith("y") and c != "days_to_event"]
    feats = feature_sets(cols)["fused"]
    y = df["y"].to_numpy()
    folds = list(GroupKFold(n_splits=config.N_FOLDS).split(df, y, df["patient_id"].to_numpy()))
    p = oof_scores(df, feats, folds)
    if seed == DEV_SEED:
        frozen_threshold = operating_point(df, p, BUDGET)["threshold"]   # set once, never re-tuned
    alert = p >= frozen_threshold

    pos = df[df["y"] == 1].copy()
    pos["event_day"] = pos["day"] + pos["days_to_event"]
    pos["alert"] = alert[y == 1]
    per_event = pos.groupby(["patient_id", "event_day"])["alert"].max()
    per_patient_event = pos.groupby("patient_id")["alert"].max()
    per_patient = df.assign(alert=alert).groupby("patient_id")["alert"].agg(["sum", "count"])
    per_26wk = per_patient["sum"] / per_patient["count"] * 26

    tp = int((alert & (y == 1)).sum())
    results[str(seed)] = {
        "role": "development" if seed == DEV_SEED else "confirmatory (threshold and settings not re-tuned)",
        "auroc": round(float(roc_auc_score(y, p)), 4),
        "frozen_threshold": frozen_threshold,
        "alerts_per_100_patient_weeks": round(100 * float(alert.mean()), 2),
        "window_sensitivity": round(tp / max(1, int(y.sum())), 3),
        "window_ppv": round(tp / max(1, int(alert.sum())), 3),
        "events_with_a_scored_window": int(len(per_event)),
        "event_level_sensitivity": round(float(per_event.mean()), 3),
        "patients_alerted_at_least_once_pct": round(100 * float((per_patient["sum"] > 0).mean()), 1),
        "mean_alerts_per_patient_per_26_weeks": round(float(per_26wk.mean()), 2),
        "non_event_alerts_per_event_alert": round(float((alert & (y == 0)).sum()) / max(1, tp), 2),
        "mean_predicted_risk": round(float(p.mean()), 4),
        "observed_event_rate": round(float(y.mean()), 4),
    }
    print(seed, json.dumps(results[str(seed)]), flush=True)

(ROOT / "model" / "alert_burden.json").write_text(json.dumps(results, indent=2))
