import json
import numpy as np
import pandas as pd
import xgboost as xgb
from config import BASE_DIR
from dataset import FEATURE_COLUMNS
from survival_utils import failure_probability
from priority_utils import assign_priority, PRIORITY_ORDER
from explain_utils import build_causes

models_dir = BASE_DIR / "models"
results_dir = BASE_DIR / "results"

STORE_MIN_P = 0.02
DETECTOR_ALERT_RATE = 0.005


def load_survival(version):
    booster = xgb.Booster()
    booster.load_model(str(models_dir / (version + ".json")))
    with open(models_dir / (version + "_baseline.json")) as f:
        info = json.load(f)
    return {
        "version": version,
        "booster": booster,
        "baseline": np.array(info["baseline_cumulative_hazard"]),
        "features": info["features"],
    }


def load_detector():
    model = xgb.XGBClassifier()
    model.load_model(str(models_dir / "detector_v1.json"))

    threshold = None
    honest_file = results_dir / "detector_honest.csv"
    if honest_file.exists():
        table = pd.read_csv(honest_file)
        row = table[np.isclose(table["val_alert_rate"], DETECTOR_ALERT_RATE)]
        if len(row) > 0:
            threshold = float(row["threshold"].iloc[0])

    if threshold is None:
        with open(models_dir / "detector_v1_meta.json") as f:
            threshold = float(json.load(f)["threshold"])

    return {"version": "detector_v1", "model": model, "threshold": threshold}


def stored_mask(out):
    return (
        (out["priority"] != "NONE")
        | (out["p_fail_7"] >= STORE_MIN_P)
        | (out["p_fail_30"] >= STORE_MIN_P)
    ).to_numpy()


def assess_snapshot(df, survival, detector):
    features = survival["features"]
    x = df[features]

    margin = survival["booster"].predict(xgb.DMatrix(x), output_margin=True)
    probability = failure_probability(margin, survival["baseline"], [7, 30, 90])
    priority = assign_priority(probability[:, 0], probability[:, 1], probability[:, 2])
    anomaly = detector["model"].predict_proba(df[FEATURE_COLUMNS])[:, 1]

    out = pd.DataFrame({
        "drive_id": df["drive_id"].to_numpy(),
        "date": df["date"].to_numpy(),
        "anomaly_score": np.round(anomaly, 4),
        "anomaly_flag": anomaly >= detector["threshold"],
        "log_risk": margin.astype("float32"),
        "p_fail_7": np.round(probability[:, 0], 5),
        "p_fail_30": np.round(probability[:, 1], 5),
        "p_fail_90": np.round(probability[:, 2], 5),
        "priority": priority,
        "model_version": survival["version"],
        "top_attribute": "",
        "top_cause": "",
        "cause_detail": "",
    })

    selected = np.where(stored_mask(out))[0]

    if len(selected) > 0:
        chosen = x.iloc[selected]
        contribs = survival["booster"].predict(xgb.DMatrix(chosen), pred_contribs=True)
        notes, tops, details = build_causes(contribs, chosen.to_numpy(), features)
        out.loc[selected, "top_cause"] = notes
        out.loc[selected, "top_attribute"] = tops
        out.loc[selected, "cause_detail"] = details

    return out


def rank_queue(out):
    ranked = out.copy()
    ranked["priority_rank"] = ranked["priority"].map(PRIORITY_ORDER)
    ranked = ranked.sort_values(["priority_rank", "p_fail_30"], ascending=[True, False])
    return ranked.drop(columns=["priority_rank"])
