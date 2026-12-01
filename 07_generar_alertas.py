"""Genera alertas agrupadas sobre el conjunto experimental ya caracterizado.

No carga el CSV original de 8 GB ni recalcula características. Usa el modelo
validado y el archivo dataset_features.parquet producido por el paso 03.
"""
from __future__ import annotations

from pathlib import Path
import json
import joblib
import pandas as pd

INPUT = Path("data/processed/dataset_features.parquet")
ARTIFACTS = Path("artifacts")
REPORTS = Path("reports")
MODEL_NAME = "XGBoost"
PARTITION_TO_ANALYZE = "test"  # Usar "all" solo para una demostración integral.


def get_threshold() -> float:
    results = pd.read_csv(REPORTS / "resultados_indicadores.csv")
    value = results.loc[results["model"] == MODEL_NAME, "threshold"]
    if value.empty or pd.isna(value.iloc[0]):
        raise RuntimeError(f"No existe un umbral válido para {MODEL_NAME}.")
    return float(value.iloc[0])


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError("No existe dataset_features.parquet. Ejecute antes 01–06.")

    REPORTS.mkdir(exist_ok=True)
    features = joblib.load(ARTIFACTS / "features_list.pkl")
    models = joblib.load(ARTIFACTS / "modelos_entrenados.pkl")
    model = models[MODEL_NAME]["model"]
    threshold = get_threshold()

    # Solo se leen columnas necesarias: mantiene bajo el consumo de memoria.
    event_columns = [
        "Login Timestamp", "IP Address", "User ID", "campaign_id", "campaign_start_at",
        "dataset_split", "login_failed", "is_password_spray_event",
    ]
    df = pd.read_parquet(INPUT, columns=list(dict.fromkeys(event_columns + features)))
    if PARTITION_TO_ANALYZE != "all":
        df = df.loc[df["dataset_split"] == PARTITION_TO_ANALYZE].copy()
    df["Login Timestamp"] = pd.to_datetime(df["Login Timestamp"])

    probabilities = model.predict_proba(df[features].fillna(0))[:, 1]
    df["attack_probability"] = probabilities
    df["model_alert"] = (probabilities >= threshold).astype(int)
    alerts = df.loc[df["model_alert"] == 1].copy()

    # Se crea un incidente por origen y ventana, no una alerta aislada por evento.
    alerts["alert_window"] = alerts["Login Timestamp"].dt.floor("30min")
    grouped = alerts.groupby(["IP Address", "alert_window"], as_index=False).agg(
        first_alert_at=("Login Timestamp", "min"),
        last_alert_at=("Login Timestamp", "max"),
        affected_users=("User ID", "nunique"),
        alerted_events=("model_alert", "size"),
        failed_events=("login_failed", "sum"),
        max_probability=("attack_probability", "max"),
        mean_probability=("attack_probability", "mean"),
        campaign_id=("campaign_id", lambda x: x.dropna().iloc[0] if x.notna().any() else pd.NA),
    )
    grouped["severity"] = pd.cut(
        grouped["max_probability"], bins=[0, 0.60, 0.80, 1.000001],
        labels=["Medium", "High", "Critical"], include_lowest=True,
    )
    grouped = grouped.sort_values(["severity", "max_probability"], ascending=[True, False])

    output = REPORTS / f"alertas_agrupadas_{PARTITION_TO_ANALYZE}_{MODEL_NAME}.csv"
    grouped.to_csv(output, index=False)
    evidence = {
        "model": MODEL_NAME,
        "threshold": threshold,
        "partition_analyzed": PARTITION_TO_ANALYZE,
        "events_analyzed": int(len(df)),
        "event_alerts": int(len(alerts)),
        "grouped_incidents": int(len(grouped)),
    }
    with open(REPORTS / "resumen_alertas.json", "w", encoding="utf-8") as file:
        json.dump(evidence, file, ensure_ascii=False, indent=2)

    print(json.dumps(evidence, ensure_ascii=False, indent=2))
    print(f"Alertas agrupadas guardadas en: {output}")


if __name__ == "__main__":
    main()
