"""Genera incidentes correlacionados por origen y continuidad temporal.

Se crea un incidente por cada secuencia de alertas de la misma IP sin pausas
mayores a 30 minutos. Esto evita que una campaña se fragmente al cruzar una
ventana fija de reloj.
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
PARTITION_TO_ANALYZE = "test"
INACTIVITY_GAP = pd.Timedelta(minutes=30)


def threshold_for_model() -> float:
    values = pd.read_csv(REPORTS / "resultados_indicadores.csv")
    value = values.loc[values["model"] == MODEL_NAME, "threshold"]
    if value.empty or pd.isna(value.iloc[0]):
        raise RuntimeError(f"No existe un umbral válido para {MODEL_NAME}.")
    return float(value.iloc[0])


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    features = joblib.load(ARTIFACTS / "features_list.pkl")
    model = joblib.load(ARTIFACTS / "modelos_entrenados.pkl")[MODEL_NAME]["model"]
    threshold = threshold_for_model()
    columns = [
        "Login Timestamp", "IP Address", "User ID", "campaign_id", "campaign_start_at",
        "dataset_split", "login_failed", "is_password_spray_event", *features,
    ]
    df = pd.read_parquet(INPUT, columns=list(dict.fromkeys(columns)))
    if PARTITION_TO_ANALYZE != "all":
        df = df.loc[df["dataset_split"] == PARTITION_TO_ANALYZE].copy()
    df["Login Timestamp"] = pd.to_datetime(df["Login Timestamp"])
    df["attack_probability"] = model.predict_proba(df[features].fillna(0))[:, 1]
    alerts = df.loc[df["attack_probability"] >= threshold].copy()
    alerts = alerts.sort_values(["IP Address", "Login Timestamp"], kind="mergesort")

    # Nueva secuencia solo si la IP estuvo inactiva más de 30 minutos.
    gap = alerts.groupby("IP Address")["Login Timestamp"].diff()
    alerts["new_incident"] = gap.isna() | (gap > INACTIVITY_GAP)
    alerts["incident_sequence"] = alerts.groupby("IP Address")["new_incident"].cumsum().astype(int)
    alerts["incident_id"] = (
        "INC-" + alerts["IP Address"].astype(str).str.replace(".", "-", regex=False)
        + "-" + alerts["incident_sequence"].astype(str).str.zfill(3)
    )

    incidents = alerts.groupby("incident_id", as_index=False).agg(
        source_ip=("IP Address", "first"),
        first_alert_at=("Login Timestamp", "min"),
        last_alert_at=("Login Timestamp", "max"),
        affected_users=("User ID", "nunique"),
        alerted_events=("attack_probability", "size"),
        failed_events=("login_failed", "sum"),
        max_probability=("attack_probability", "max"),
        mean_probability=("attack_probability", "mean"),
        campaign_id=("campaign_id", lambda x: x.dropna().iloc[0] if x.notna().any() else pd.NA),
    )
    incidents["duration_seconds"] = (
        incidents["last_alert_at"] - incidents["first_alert_at"]
    ).dt.total_seconds()
    incidents["severity"] = pd.cut(
        incidents["max_probability"], bins=[0, 0.60, 0.80, 1.000001],
        labels=["Medium", "High", "Critical"], include_lowest=True,
    )
    incidents = incidents.sort_values(["max_probability", "affected_users"], ascending=False)

    output = REPORTS / f"incidentes_correlacionados_{PARTITION_TO_ANALYZE}_{MODEL_NAME}.csv"
    incidents.to_csv(output, index=False)
    summary = {
        "model": MODEL_NAME,
        "threshold": threshold,
        "partition_analyzed": PARTITION_TO_ANALYZE,
        "inactivity_gap_minutes": int(INACTIVITY_GAP.total_seconds() / 60),
        "events_analyzed": int(len(df)),
        "event_alerts": int(len(alerts)),
        "correlated_incidents": int(len(incidents)),
        "incidents_with_campaign": int(incidents["campaign_id"].notna().sum()),
        "incidents_without_campaign": int(incidents["campaign_id"].isna().sum()),
    }
    with open(REPORTS / "resumen_incidentes.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Incidentes correlacionados guardados en: {output}")


if __name__ == "__main__":
    main()
