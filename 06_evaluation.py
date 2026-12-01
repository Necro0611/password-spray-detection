from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from pipeline_utils import baseline_password_spray_rule

ARTIFACTS = Path("artifacts")
REPORTS = Path("reports")
SEED = 42


def metrics(y_true, y_pred, scores=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    result = {
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_tpr": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
    }
    if scores is not None and len(np.unique(y_true)) == 2:
        result["pr_auc"] = float(average_precision_score(y_true, scores))
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
    return result


def choose_threshold(y_true, probabilities):
    # Selección solo con validación: máximo F1; desempate por mayor precisión.
    candidates = np.linspace(0.05, 0.95, 91)
    ranked = []
    for threshold in candidates:
        pred = (probabilities >= threshold).astype(int)
        ranked.append((f1_score(y_true, pred, zero_division=0), precision_score(y_true, pred, zero_division=0), threshold))
    return max(ranked)[2]


def campaign_latency(metadata: pd.DataFrame, event_predictions: np.ndarray):
    frame = metadata.loc[metadata["campaign_id"].notna(), ["campaign_id", "campaign_start_at", "Login Timestamp"]].copy()
    frame["alert"] = event_predictions[metadata["campaign_id"].notna().to_numpy()]
    rows = []
    for campaign_id, group in frame.groupby("campaign_id"):
        first = group.loc[group.alert == 1, "Login Timestamp"].min()
        start = group["campaign_start_at"].iloc[0]
        rows.append({
            "campaign_id": campaign_id,
            "detected": bool(pd.notna(first)),
            "detection_latency_seconds": None if pd.isna(first) else float((first - start).total_seconds()),
        })
    result = pd.DataFrame(rows)
    return result, {
        "campaign_detection_rate": float(result.detected.mean()) if len(result) else 0.0,
        "mean_latency_seconds": float(result.loc[result.detected, "detection_latency_seconds"].mean()) if result.detected.any() else None,
        "median_latency_seconds": float(result.loc[result.detected, "detection_latency_seconds"].median()) if result.detected.any() else None,
    }


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    data = joblib.load(ARTIFACTS / "data_splits.pkl")
    models = joblib.load(ARTIFACTS / "modelos_entrenados.pkl")
    metadata_test = pd.read_parquet(ARTIFACTS / "test_metadata.parquet")
    Xv, yv = data["X_val"], data["y_val"].to_numpy()
    Xt, yt = data["X_test"], data["y_test"].to_numpy()
    Xv_scaled, Xt_scaled = data["X_val_scaled"], data["X_test_scaled"]
    rows, all_results = [], {}

    supervised = [("XGBoost", Xv, Xt), ("RandomForest", Xv, Xt), ("LogisticRegression", Xv_scaled, Xt_scaled)]
    for name, x_val, x_test in supervised:
        model = models[name]["model"]
        threshold = choose_threshold(yv, model.predict_proba(x_val)[:, 1])
        start = time.perf_counter()
        scores = model.predict_proba(x_test)[:, 1]
        elapsed = time.perf_counter() - start
        pred = (scores >= threshold).astype(int)
        values = metrics(yt, pred, scores)
        latency_df, campaign_stats = campaign_latency(metadata_test, pred)
        latency_df.to_csv(REPORTS / f"latencia_{name}.csv", index=False)
        values.update({"model": name, "threshold": float(threshold), "inference_ms_total": elapsed * 1000, **campaign_stats})
        all_results[name] = values
        rows.append(values)

    iso = models["IsolationForest"]["model"]
    # score_samples: menor puntaje = más anómalo. Umbral definido con percentil de validación normal.
    iso_val_scores = -iso.score_samples(Xv)
    iso_test_scores = -iso.score_samples(Xt)
    threshold = float(np.quantile(iso_val_scores[yv == 0], 0.99))
    iso_pred = (iso_test_scores >= threshold).astype(int)
    values = metrics(yt, iso_pred, iso_test_scores)
    latency_df, campaign_stats = campaign_latency(metadata_test, iso_pred)
    latency_df.to_csv(REPORTS / "latencia_IsolationForest.csv", index=False)
    values.update({"model": "IsolationForest", "threshold": threshold, **campaign_stats})
    all_results["IsolationForest"] = values
    rows.append(values)

    baseline_pred = baseline_password_spray_rule(metadata_test)
    values = metrics(yt, baseline_pred)
    latency_df, campaign_stats = campaign_latency(metadata_test, baseline_pred)
    latency_df.to_csv(REPORTS / "latencia_regla_base.csv", index=False)
    values.update({"model": "Regla base reproducible", "threshold": None, **campaign_stats})
    all_results["Regla base reproducible"] = values
    rows.append(values)

    pd.DataFrame(rows).to_csv(REPORTS / "resultados_indicadores.csv", index=False)
    with open(REPORTS / "resumen_resultados.json", "w", encoding="utf-8") as out:
        json.dump(all_results, out, ensure_ascii=False, indent=2)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Resultados guardados en {REPORTS}")


if __name__ == "__main__":
    main()
